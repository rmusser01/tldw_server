"""Mounted chunking template routes share an owner-scoped store and bound named reads."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import chunking_templates as routes
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.runtime import chunk_template_ops
from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry

pytestmark = pytest.mark.integration
PATH = "/chunking/templates"
PAYLOAD = {
    "name": "custom",
    "tags": ["article"],
    "template": {
        "chunking": {"method": "words", "config": {"max_size": 2, "overlap": 0}},
        "classifier": {"media_types": ["article"]},
    },
}


def _client(db):
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_request_user] = lambda: SimpleNamespace(id="1")
    app.dependency_overrides[routes.get_media_db_for_user] = lambda: db
    return TestClient(app)


class _ListOnly:
    def list_chunking_templates(self, **kwargs):
        if kwargs.get("user_id") != "1":
            raise ValueError(f"unexpected user_id: {kwargs.get('user_id')!r}")
        return []


class _CreateOnly:
    def create_chunking_template(self, **kwargs):
        raise AssertionError("a write-only adapter cannot return or find the saved template")


@pytest.fixture
def clean_fallback_templates():
    saved = {owner: bucket.copy() for owner, bucket in routes._FALLBACK_TEMPLATES.items()}
    routes._FALLBACK_TEMPLATES.clear()
    try:
        yield routes._FALLBACK_TEMPLATES
    finally:
        routes._FALLBACK_TEMPLATES.clear()
        routes._FALLBACK_TEMPLATES.update(saved)


@pytest.fixture(params=[object, _ListOnly, _CreateOnly])
def limited(request, monkeypatch, clean_fallback_templates):
    monkeypatch.setenv("CHUNKING_TEMPLATES_FALLBACK_ENABLED", "1")
    with _client(request.param()) as client:
        yield client


def test_limited_catalog_round_trip(limited):
    create = limited.post(PATH, json=PAYLOAD)
    assert create.status_code == 201
    assert create.headers["X-Template-DB-Capability"] == "fallback"
    match = limited.post(f"{PATH}/match", params={"media_type": "article"})
    assert match.status_code == 200
    assert match.headers["X-Template-DB-Capability"] == "fallback"
    assert [row["name"] for row in match.json()["matches"]] == ["custom"]
    assert limited.get(PATH, params={"include_custom": False}).json()["total"] == 0
    changed = limited.put(f"{PATH}/custom", json={"description": "Updated"})
    assert changed.status_code == 200
    assert changed.json()["version"] == 2
    assert limited.get(f"{PATH}/custom").json() == changed.json()
    applied = limited.post(f"{PATH}/apply", json={"template_name": "custom", "text": "One two three four"})
    assert applied.status_code == 200
    assert applied.json()["chunks"]
    assert limited.delete(f"{PATH}/custom").status_code == 204
    assert limited.get(f"{PATH}/custom").status_code == 404


def test_learn_conflict_preserves_existing_template_and_counts_one_create(limited, monkeypatch):
    counts = []
    registry = get_metrics_registry()
    monkeypatch.setattr(registry, "increment", lambda name, *args, **kwargs: counts.append(name))
    created = limited.post(PATH, json=PAYLOAD)
    assert created.status_code == 201
    assert counts.count("chunking_templates_create_total") == 1
    duplicate = limited.post(f"{PATH}/learn", json={"name": "custom", "save": True})
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"]["error_code"] == "CONFLICT"
    assert limited.get(f"{PATH}/custom").json() == created.json()
    assert counts.count("chunking_templates_create_total") == 1


def test_disabled_fallback_applies_to_saving_learned_templates(limited, monkeypatch):
    monkeypatch.setenv("CHUNKING_TEMPLATES_FALLBACK_ENABLED", "0")
    assert limited.post(f"{PATH}/learn", json={"name": "learned"}).status_code == 200
    denied = limited.post(f"{PATH}/learn", json={"name": "learned", "save": True})
    assert denied.status_code == 500
    assert denied.json()["detail"]["error_code"] == "FALLBACK_DISABLED"
    monkeypatch.setenv("CHUNKING_TEMPLATES_FALLBACK_ENABLED", "1")
    assert limited.get(f"{PATH}/learned").status_code == 404


@pytest.mark.parametrize("backend_name", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_named_operations_do_not_list_the_catalog(backend_name, request, tmp_path, monkeypatch):
    backend = request.getfixturevalue("pg_restricted_backend") if backend_name == "postgres" else None
    db = MediaDatabase(tmp_path / "templates.db", client_id="1", backend=backend)
    try:
        with db.transaction() as conn:
            db._executemany_with_connection(
                conn,
                "INSERT INTO ChunkingTemplates (uuid, name, template_json, is_builtin, client_id, user_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(str(uuid4()), f"row-{i}", json.dumps(PAYLOAD["template"]), i == 0, "1", "1") for i in range(1000)],
            )

        list_calls = []
        list_templates = db.list_chunking_templates

        def count_list(*args, **kwargs):
            list_calls.append(kwargs)
            return list_templates(*args, **kwargs)

        monkeypatch.setattr(db, "list_chunking_templates", count_list)
        named_reads = []
        get = chunk_template_ops.get_chunking_template

        def count_get(*args, **kwargs):
            named_reads.append(kwargs.get("name"))
            return get(*args, **kwargs)

        monkeypatch.setattr(chunk_template_ops, "get_chunking_template", count_get)
        with _client(db) as client:
            assert client.get(f"{PATH}/row-999").status_code == 200
            named_reads.clear()
            updated = client.put(f"{PATH}/row-999", json={"description": "changed"})
            assert updated.status_code == 200
            assert updated.json()["version"] == 2
            assert updated.json()["description"] == "changed"
            assert named_reads == ["row-999"]
            conflict = client.post(f"{PATH}/learn", json={"name": "row-999", "save": True})
            assert conflict.status_code == 409
            assert client.get(f"{PATH}/row-999").json() == updated.json()
            assert client.put(f"{PATH}/row-0", json={"description": "invalid"}).status_code == 400
            assert client.delete(f"{PATH}/row-0").status_code == 400
            assert client.delete(f"{PATH}/row-999").status_code == 204
            assert client.put(f"{PATH}/missing", json={"description": "x"}).status_code == 404
            assert client.delete(f"{PATH}/missing").status_code == 404
            assert client.post(f"{PATH}/apply", json={"template_name": "missing", "text": "Words"}).status_code == 404
        assert list_calls == []
    finally:
        db.release_context_connection()
        db.close_connection()


def test_partial_native_reader_keeps_fallback_edits_visible_and_reports_storage(
    monkeypatch, clean_fallback_templates
):
    row = {
        "id": 3,
        "uuid": str(uuid4()),
        "name": "custom",
        "template_json": json.dumps(PAYLOAD["template"]),
        "user_id": "1",
        "is_builtin": False,
        "description": "on disk",
        "version": 4,
        "tags": ["article"],
        "created_at": "2026-11-01T00:00:00Z",
        "updated_at": "2026-11-01T00:00:00Z",
    }

    class ReadOnly:
        def get_chunking_template(self, *, name, owner_user_id):
            return row if (name, owner_user_id) == ("custom", "1") else None

        def list_chunking_templates(self, **filters):
            assert filters["user_id"] == "1"
            return [row]

    monkeypatch.setenv("CHUNKING_TEMPLATES_FALLBACK_ENABLED", "1")
    with _client(ReadOnly()) as client:
        assert client.get(f"{PATH}/custom").headers["X-Template-DB-Capability"] == "native"
        changed = client.put(f"{PATH}/custom", json={"description": "in memory"})
        assert changed.status_code == 200
        assert changed.json()["version"] == 5
        assert client.get(PATH).json()["templates"] == [changed.json()]
        assert client.get(f"{PATH}/custom").headers["X-Template-DB-Capability"] == "fallback"
        assert client.delete(f"{PATH}/custom").status_code == 204
        assert client.get(f"{PATH}/custom").status_code == 404
        assert client.get(PATH).json()["total"] == 0
        monkeypatch.setenv("CHUNKING_TEMPLATES_FALLBACK_ENABLED", "0")
        assert client.get(f"{PATH}/custom").json()["description"] == "on disk"
        assert client.delete(f"{PATH}/custom").json()["detail"]["error_code"] == "FALLBACK_DISABLED"


def test_disabled_fallback_allows_supported_writes_on_listless_adapters(monkeypatch):
    class NamedWriter:
        def create_chunking_template(self, **fields):
            self.row = dict(
                fields,
                id=1,
                uuid=str(uuid4()),
                version=1,
                created_at="2026-11-01T00:00:00Z",
                updated_at="2026-11-01T00:00:00Z",
            )
            return self.row

        def get_chunking_template(self, *, name, owner_user_id):
            return self.row if self.row["name"] == name and self.row["user_id"] == owner_user_id else None

    monkeypatch.setenv("CHUNKING_TEMPLATES_FALLBACK_ENABLED", "0")
    with _client(NamedWriter()) as client:
        saved = client.post(PATH, json=PAYLOAD)
        assert saved.status_code == 201
        assert saved.headers["X-Template-DB-Capability"] == "native"
        assert client.get(f"{PATH}/custom").json() == saved.json()
        assert client.post(f"{PATH}/match").json()["detail"]["error_code"] == "FALLBACK_DISABLED"


def test_list_only_adapter_resolves_existing_rows_and_protects_builtins(
    monkeypatch, clean_fallback_templates
):
    rows = [
        {
            "id": number,
            "uuid": str(uuid4()),
            "name": name,
            "description": name,
            "template_json": json.dumps(PAYLOAD["template"]),
            "is_builtin": builtin,
            "user_id": owner,
            "tags": ["article"],
            "version": 1,
            "created_at": "2026-11-01T00:00:00Z",
            "updated_at": "2026-11-01T00:00:00Z",
        }
        for number, (name, builtin, owner) in enumerate(
            [("native-custom", False, "1"), ("shared", True, None)],
            start=1,
        )
    ]

    class Catalog:
        def list_chunking_templates(self, **filters):
            assert filters["user_id"] == "1"
            return list(rows)

    monkeypatch.setenv("CHUNKING_TEMPLATES_FALLBACK_ENABLED", "1")
    with _client(Catalog()) as client:
        for name in ("native-custom", "shared"):
            result = client.post(f"{PATH}/apply", json={"template_name": name, "text": "One two three four"})
            assert result.status_code == 200
            assert client.get(f"{PATH}/{name}").status_code == 200
        assert client.put(f"{PATH}/shared", json={"description": "forbidden"}).status_code == 400
        assert client.delete(f"{PATH}/shared").status_code == 400
        assert client.post(f"{PATH}/learn", json={"name": "shared", "save": True}).status_code == 409
        updated = client.put(f"{PATH}/native-custom", json={"description": "updated"})
        assert updated.status_code == 200
        assert updated.json()["version"] == 2
        assert client.get(f"{PATH}/native-custom").json() == updated.json()
        assert client.delete(f"{PATH}/native-custom").status_code == 204
        assert client.get(f"{PATH}/native-custom").status_code == 404
        assert [row["name"] for row in client.get(PATH).json()["templates"]] == ["shared"]
        assert [row["name"] for row in client.post(f"{PATH}/match?media_type=article").json()["matches"]] == ["shared"]
        assert client.post(f"{PATH}/apply", json={"template_name": "native-custom", "text": "Words"}).status_code == 404


def test_apply_hides_named_lookup_errors_without_scanning_catalog():
    class Broken:
        def get_chunking_template(self, **kwargs):
            raise RuntimeError("database location /private/template.db")

        def list_chunking_templates(self, **kwargs):
            raise AssertionError("a failing named reader cannot be replaced by a catalog scan")

    with _client(Broken()) as client:
        result = client.post(f"{PATH}/apply", json={"template_name": "custom", "text": "One two"})
        assert result.status_code == 500
        assert "/private/template.db" not in result.text


def test_list_and_update_adapter_reloads_via_list_without_get(monkeypatch, clean_fallback_templates):
    row = {
        "id": 7,
        "uuid": str(uuid4()),
        "name": "custom",
        "description": "before",
        "template_json": json.dumps(PAYLOAD["template"]),
        "is_builtin": False,
        "user_id": "1",
        "tags": ["article"],
        "version": 1,
        "created_at": "2026-11-01T00:00:00Z",
        "updated_at": "2026-11-01T00:00:00Z",
    }

    class ListAndUpdateOnly:
        def __init__(self):
            self.list_user_ids = []
            self.updates = []

        def list_chunking_templates(self, **filters):
            self.list_user_ids.append(filters.get("user_id"))
            return [dict(row)]

        def update_chunking_template(self, *, name, owner_user_id, **fields):
            self.updates.append((name, owner_user_id, dict(fields)))
            if name != row["name"] or owner_user_id != row["user_id"]:
                return False
            row.update(fields)
            row["version"] += 1
            return True

    adapter = ListAndUpdateOnly()
    monkeypatch.setenv("CHUNKING_TEMPLATES_FALLBACK_ENABLED", "1")
    with _client(adapter) as client:
        updated = client.put(f"{PATH}/custom", json={"description": "after"})
        assert updated.status_code == 200
        assert updated.json()["description"] == "after"
        assert updated.json()["version"] == 2
        assert adapter.updates == [("custom", "1", {"description": "after"})]
        assert adapter.list_user_ids == ["1", "1"]
        assert client.get(f"{PATH}/custom").json() == updated.json()
        assert clean_fallback_templates == {}
