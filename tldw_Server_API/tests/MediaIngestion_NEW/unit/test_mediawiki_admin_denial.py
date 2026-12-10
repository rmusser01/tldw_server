"""TASK-13950.222/.221 (R2, I8): MediaWiki imports embed through the runtime and record an admin denial per item.

The request's key (``api_key_vector_db``) pays for its own import and bypasses the shared cache, but it is a raw key,
so the provider's ``allowed_models`` still applies (O2, as K ships it). No test reaches a provider.
"""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.api import get_media_repository, managed_media_database
from tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki import Media_Wiki
from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIAL_CASES,
    DENIED_MODEL,
    deny,
    engine_must_not_run,  # noqa: F401 - a pytest fixture, used by name
    provider_503,
    record_runtime_calls,
    set_provider_override,
)
from tldw_Server_API.tests.MediaIngestion_NEW.unit.test_mediawiki_checkpoint_resume import _dump, _import

pytestmark = pytest.mark.unit

OPENAI_ID = "openai:text-embedding-3-small"


class _Chroma:
    def __init__(self, **_kwargs):
        self.stored: list[dict] = []

    def store_in_chroma(self, **kwargs):
        self.stored.append(kwargs)

    def close(self):
        return None


@pytest.fixture
def writer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # checkpoints are written next to the working directory
    with managed_media_database(client_id="71", db_path=str(tmp_path / "owner.db")) as db:
        yield get_media_repository(db)


@pytest.fixture(autouse=True)
def _vector_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(Media_Wiki, "settings", {"USER_DB_BASE_DIR": str(tmp_path), "SINGLE_USER_FIXED_ID": 1})
    monkeypatch.setattr(Media_Wiki, "ChromaDBManager", _Chroma)


def _store(api_name: str, api_key: str | None = None) -> tuple[bool, str]:
    return Media_Wiki._store_mediawiki_chunks_in_vector_db(
        chunks=[{"text": "Harbor lighthouse beacon."}],
        media_id=1,
        title="Page",
        wiki_name="Harbor",
        page_id=1,
        revision_id=1,
        api_name_vector_db=api_name,
        api_key_vector_db=api_key,
        chroma_manager=_Chroma(),
    )


def _items(tmp_path, writer_):
    dump = _dump(tmp_path / "dump.xml", [(1, "Lighthouse", [11]), (2, "Beacon", [21])])
    events = list(_import(dump, writer_, store_to_vector_db=True, api_name_vector_db=f"huggingface:{DENIED_MODEL}"))
    assert events[-1]["type"] == "summary", events[-1]  # the stream finishes
    return [event["data"] for event in events if event["type"] == "item_result"]


# ---- the import reaches the batch function with its own key ------------------------------


def test_mediawiki_reaches_the_batch_function_with_the_request_key(monkeypatch):
    runtime_calls = record_runtime_calls(monkeypatch)
    ok, message = _store(OPENAI_ID, "request-key")

    assert ok, message
    (call,) = runtime_calls
    assert (call["provider"], call["model_id"], call["api_key"], call["api_url"], call["cache_scope_sensitive"]) == (
        "openai",
        OPENAI_ID,
        "request-key",
        None,
        True,
    )


def test_mediawiki_degrades_on_a_provider_503_as_before(tmp_path, writer, monkeypatch):
    provider_503(monkeypatch)

    items = _items(tmp_path, writer)

    assert len(items) == 2
    for item in items:
        assert item["status"] == "Warning"
        assert "Skipped vector storage (Embedding generation failed: upstream" in item["message"], item["message"]


# ---- each item records the refusal; a raw request key keeps the allowlist (O2) -----------


@pytest.mark.parametrize("case", DENIAL_CASES)
@pytest.mark.usefixtures("engine_must_not_run")
def test_every_item_records_the_refusal_and_the_stream_finishes(case, tmp_path, writer):
    deny(case)

    items = _items(tmp_path, writer)

    assert len(items) == 2
    for item in items:
        assert item["status"] == "Warning"
        assert f"Skipped vector storage (Embedding refused: {case})." in item["message"], item["message"]


@pytest.mark.usefixtures("engine_must_not_run")
def test_request_key_keeps_the_allowlist():
    # A raw request key is not a runtime-issued handle on the user's own key, so allowed_models applies (O2).
    set_provider_override("openai", allowed_models=["some-other-model"])

    assert _store(OPENAI_ID, "request-key") == (False, "Embedding refused: model_not_allowed")
