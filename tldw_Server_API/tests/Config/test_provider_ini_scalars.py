"""Provider model identifiers and Google SafeSearch tokens read from config.txt."""
from configparser import ConfigParser
from pathlib import Path
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core import config, http_client
from tldw_Server_API.app.core.Web_Scraping import WebSearch_APIs as web_search

STOCK = Path(config.__file__).resolve().parents[2] / "Config_Files" / "config.txt"


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    for key in ("TLDW_CONFIG_FILE", "TLDW_CONFIG_PATH", "TLDW_CONFIG_DIR", "CLAIMS_EMBED_MODEL_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "db"))
    config.clear_config_cache()
    yield
    config.clear_config_cache()


def test_shipped_provider_tokens_are_valid_ini_scalars(monkeypatch):
    parser = ConfigParser(interpolation=None)
    parser.read(STOCK)
    assert parser.get("Claims", "CLAIMS_EMBED_MODEL_ID") == ""
    assert parser.get("Search-Engines", "google_safe_search") == "active"
    monkeypatch.setenv("TLDW_CONFIG_FILE", str(STOCK))
    assert config.load_settings()["CLAIMS_EMBED_MODEL_ID"] == ""
    assert config.load_and_log_configs()["search_engines"]["google_safe_search"] == "active"


@pytest.mark.parametrize(
    ("model", "safe", "override", "expected_model", "expected_safe"),
    [
        ('""', '"active"', None, "", "active"),
        ("'private/encoder'", "'off'", None, "private/encoder", "off"),
        ("custom-model", "off", "env-selected", "env-selected", "off"),
    ],
)
def test_legacy_settings_feed_real_provider_calls(
    model, safe, override, expected_model, expected_safe, tmp_path, monkeypatch
):
    from tldw_Server_API.app.core.Claims_Extraction import claims_service
    from tldw_Server_API.app.core.Embeddings import ChromaDB_Library

    source = tmp_path / "legacy.ini"
    source.write_text(
        f"[Claims]\nCLAIMS_EMBED=true\nCLAIMS_EMBED_MODEL_ID={model}\n"
        "[Embeddings]\nembedding_provider=local\nembedding_model=default-encoder\n"
        "[Search-Engines]\nsearch_engine_api_url_google=https://93.184.216.34/search\n"
        f"google_safe_search={safe}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TLDW_CONFIG_FILE", str(source))
    if override is not None:
        monkeypatch.setenv("CLAIMS_EMBED_MODEL_ID", override)

    config.clear_config_cache()
    loaded = config.load_settings()
    assert loaded["CLAIMS_EMBED_MODEL_ID"] == expected_model
    assert loaded["CLAIMS_EMBED"] is True
    monkeypatch.setattr(claims_service, "settings", loaded)
    embed = Mock(return_value=[[0.0]])
    monkeypatch.setattr(ChromaDB_Library, "ChromaDBManager", Mock())
    monkeypatch.setattr(ChromaDB_Library, "create_embeddings_batch", embed)
    claims_service._refresh_claim_embedding(
        claim_id=1, media_id=1, chunk_index=0, old_text="old", new_text="new", user_id="1"
    )
    embed.assert_called_once()
    assert embed.call_args.kwargs["model_id_override"] == (expected_model or "default-encoder")

    # Use the settings for this file even if another test previously cached a provider config.
    monkeypatch.setattr(web_search, "get_loaded_config", config.load_and_log_configs)
    fetch = Mock(return_value={"items": []})
    monkeypatch.setattr(http_client, "fetch_json", fetch)
    web_search.search_web_google(
        search_query="example", google_search_api_key="stub", google_search_engine_id="engine",
    )
    assert fetch.call_args.kwargs["params"]["safe"] == expected_safe
    web_search.search_web_google(
        search_query="example", google_search_api_key="stub", google_search_engine_id="engine", safesearch="off",
    )
    assert fetch.call_args.kwargs["params"]["safe"] == "off"
