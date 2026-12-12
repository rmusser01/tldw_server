"""Corpus dictionary selection across the FTS and query expansion entry points."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.runtime import fts_ops
from tldw_Server_API.app.core.RAG.rag_service import synonyms_registry as registry
from tldw_Server_API.app.core.RAG.rag_service.query_expansion import multi_strategy_expansion

pytestmark = pytest.mark.unit


def write_terms(folder, corpus, value):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{corpus}.json"
    path.write_text(json.dumps({"Juniper": [value]}), encoding="utf-8")
    return path


@pytest.fixture
def config(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    config_dir = tmp_path / "selected"
    config_dir.mkdir()
    monkeypatch.setattr(registry, "_find_project_root", lambda: repo)
    monkeypatch.delenv("TLDW_CONFIG_PATH", raising=False)
    monkeypatch.setenv("TLDW_CONFIG_DIR", str(config_dir))
    return config_dir


@pytest.mark.parametrize("name", ["field_notes", "Books 2026.1", "média-2", "知識"])
def test_configuration_precedence_and_legacy_layouts(config, tmp_path, monkeypatch, name):
    write_terms(config / "Synonyms", name, "from directory")
    primary = tmp_path / "primary"
    write_terms(primary, name, "legacy")
    nested = write_terms(primary / "Synonyms", name, "primary")
    cfg = primary / "config.txt"
    cfg.touch()
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(cfg))
    assert registry.get_corpus_synonyms(name) == {"juniper": ["primary"]}
    nested.unlink()
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(primary))
    assert registry.get_corpus_synonyms(name) == {"juniper": ["legacy"]}
    monkeypatch.delenv("TLDW_CONFIG_PATH")
    assert registry.get_corpus_synonyms(name) == {"juniper": ["from directory"]}
    repo = tmp_path / "repo"
    write_terms(repo / "Config_Files/Synonyms", "other", "legacy repo")
    assert registry.get_corpus_synonyms("other") == {"juniper": ["legacy repo"]}
    write_terms(repo / "tldw_Server_API/Config_Files/Synonyms", "other", "package")
    assert registry.get_corpus_synonyms("other") == {"juniper": ["package"]}


@pytest.mark.parametrize("name", ["dir/file", "dir\\file", "../notes", ".private", "X:notes", "a\nb", "a\0b"])
def test_invalid_identifiers_do_not_trigger_dictionary_lookup(config, monkeypatch, name):
    resolve = Mock(return_value=config)
    monkeypatch.setattr(registry, "_get_config_root", resolve)
    assert registry.get_corpus_synonyms(name) == {}
    resolve.assert_not_called()


@pytest.mark.parametrize("linked", ["directory", "file"])
@pytest.mark.asyncio
async def test_outside_dictionary_never_reaches_expansion_or_fts(config, tmp_path, monkeypatch, linked):
    outside = write_terms(tmp_path / "other", "trees", "unexpected")
    directory = config / "Synonyms"
    if linked == "directory":
        directory.symlink_to(outside.parent, target_is_directory=True)
    else:
        directory.mkdir()
        (directory / "trees.json").symlink_to(outside)
    loader = Mock(wraps=json.load)
    monkeypatch.setattr(registry.json, "load", loader)
    assert registry.get_corpus_synonyms("trees") == {}
    for strategy in ("synonym", "domain"):
        assert "unexpected" not in await multi_strategy_expansion("juniper", [strategy], "trees")
    monkeypatch.setenv("DEFAULT_FTS_CORPUS", "trees")
    connection = Mock()
    db = SimpleNamespace(backend_type=BackendType.SQLITE)
    fts_ops._update_fts_media(db, connection, 1, "Tree", "juniper")
    assert connection.execute.call_args.args[1] == (1, "Tree", "juniper")
    loader.assert_not_called()


@pytest.mark.asyncio
async def test_in_root_alias_still_reaches_both_expansion_strategies_and_fts(config, monkeypatch):
    target = write_terms(config / "Synonyms", "trees", "evergreen")
    (target.parent / "flora.json").symlink_to(target.name)
    for strategy in ("synonym", "domain"):
        assert "evergreen" in await multi_strategy_expansion("juniper", [strategy], "flora")
    monkeypatch.setenv("DEFAULT_FTS_CORPUS", "flora")
    connection = Mock()
    fts_ops._update_fts_media(SimpleNamespace(backend_type=BackendType.SQLITE), connection, 1, "Tree", "juniper")
    assert connection.execute.call_args.args[1] == (1, "Tree", "juniper evergreen")
