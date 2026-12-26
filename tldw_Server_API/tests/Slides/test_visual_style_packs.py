import pytest

from tldw_Server_API.app.core.Slides.visual_style_packs import (
    _load_pack_css,
    render_pack_custom_css,
)


@pytest.mark.unit
def test_load_pack_css_rejects_path_traversal(monkeypatch, tmp_path):
    packs_dir = tmp_path / "style_packs"
    packs_dir.mkdir()
    (tmp_path / "secret.css").write_text("body { color: red; }", encoding="utf-8")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Slides.visual_style_packs._STYLE_PACKS_DIR",
        packs_dir,
    )
    _load_pack_css.cache_clear()

    try:
        assert _load_pack_css("../secret") == ""
    finally:
        _load_pack_css.cache_clear()


@pytest.mark.unit
def test_render_pack_custom_css_omits_unsafe_token_entries():
    css = render_pack_custom_css(
        style_id="notebooklm-blueprint",
        pack_id="technical_grid",
        token_overrides={
            "accent": "#7dd3fc",
            "safe_value": "rgba(125, 211, 252, 0.16)",
            "surface; color:red": "#ffffff",
            "glow": "#67e8f9;\nbackground:url(https://example.com)",
        },
    )

    assert "--accent: #7dd3fc;" in css
    assert "--safe-value: rgba(125, 211, 252, 0.16);" in css
    assert "--surface;" not in css
    assert "background:url(" not in css
    assert "https://example.com" not in css


@pytest.mark.unit
def test_registered_style_packs_have_packaged_nonempty_stylesheets():
    import tomllib
    from pathlib import Path

    from tldw_Server_API.app.core.Slides.visual_style_packs import (
        _STYLE_PACKS_DIR,
        list_visual_style_packs,
    )

    root = Path(__file__).resolve().parents[3]
    patterns = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))[
        "tool"
    ]["setuptools"]["package-data"]["tldw_Server_API"]
    package_dir = root / "tldw_Server_API"
    packaged = {p.resolve() for pattern in patterns for p in package_dir.glob(pattern)}

    packs = list_visual_style_packs()
    assert packs
    for pack in packs:
        css_path = (_STYLE_PACKS_DIR / f"{pack.pack_id}.css").resolve()
        assert css_path.is_file() and css_path.read_text(encoding="utf-8").strip()
        assert css_path in packaged
        rendered = render_pack_custom_css(
            style_id="test-style",
            pack_id=pack.pack_id,
            token_overrides=pack.default_token_overrides,
        )
        assert f'.reveal[data-style-pack="{pack.pack_id}"]' in rendered
