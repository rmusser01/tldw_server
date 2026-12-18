"""Public chunking-template validation, persistence, and selection contracts."""

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.endpoints import chunking_templates as routes
from tldw_Server_API.app.core.Chunking.templates import TemplateClassifier
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.Ingestion_Media_Processing.chunking_options import apply_chunking_template_if_any

BASE = "/chunking/templates"


@pytest.fixture
def catalog(tmp_path):
    db = MediaDatabase(db_path=str(tmp_path / "templates.db"), client_id="test")
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[routes.get_media_db_for_user] = lambda: db
    try:
        with TestClient(app) as client:
            yield client, db
    finally:
        db.close_connection()


@given(template=st.sampled_from(["{chunk}", "[{chunk}]", ""]), size=st.integers(min_value=1, max_value=100))
def test_alias_precedence_preserves_custom_options(template, size):
    """Mixed old/new spellings resolve exactly as stored legacy operations do."""
    config = routes.TemplateConfig.model_validate(
        {
            "chunking": {"method": " WORDS ", "config": {"max_size": size, "custom_option": "value"}},
            "postprocessing": [
                {
                    "type": "format_chunks",
                    "operation": "filter_empty",
                    "params": {"template": template},
                    "config": {"min_length": 9},
                }
            ],
        }
    )
    assert config.chunking == {"method": "words", "config": {"max_size": size, "custom_option": "value"}}
    assert config.postprocessing == [{"operation": "format_chunks", "config": {"template": template}}]


@pytest.mark.parametrize(("name_key", "config_key"), [("type", "params"), ("operation", "config")])
def test_stage_spellings_validate_persist_and_apply(catalog, name_key, config_key):
    client, db = catalog
    template = {
        "preprocessing": [{name_key: "normalize_whitespace", config_key: {}}],
        "chunking": {"method": "words", "config": {"max_size": 2, "overlap": 0}},
        "postprocessing": [{name_key: "format_chunks", config_key: {"template": "<{chunk}>"}}],
    }
    checked = client.post(f"{BASE}/validate", json=template).json()
    assert checked["valid"], checked
    created = client.post(BASE, json={"name": "roundtrip", "template": template})
    assert created.status_code == 201, created.text
    # Stored templates from earlier releases bypass request-time normalization.
    db.create_chunking_template(name="already-stored", template_json=json.dumps(template), user_id="1")
    for name in ("roundtrip", "already-stored"):
        applied = client.post(f"{BASE}/apply", json={"template_name": name, "text": "one    two three"})
        assert applied.json()["chunks"] == ["<one two>", "<three>"]


@pytest.mark.parametrize(
    ("bad", "field"),
    [
        ({"chunking": {"method": "unknown"}}, "chunking.method"),
        ({"preprocessing": [{"operation": "unknown"}]}, "preprocessing[0].operation"),
        ({"postprocessing": [{"type": "unknown"}]}, "postprocessing[0].operation"),
        ({"preprocessing": [{"type": "format_chunks"}]}, "preprocessing[0].operation"),
        ({"postprocessing": [{"operation": "format_chunks", "config": []}]}, "postprocessing[0].config"),
        ({"chunking": {"method": "words", "config": []}}, "chunking.config"),
        (
            {"chunking": {"method": "words", "config": {"classifier": {"priority": "high"}}}},
            "chunking.config.classifier.priority",
        ),
        ({"chunking": {"method": "words", "config": {"hierarchical": "wrong"}}}, "chunking.config.hierarchical"),
    ],
)
def test_invalid_fields_are_reported_and_do_not_change_storage(catalog, bad, field):
    client, db = catalog
    good = {"chunking": {"method": "words"}}
    db.create_chunking_template(name="existing", template_json=json.dumps(good), user_id="1")
    payload = {**good, **bad}
    result = client.post(f"{BASE}/validate", json=payload)
    assert result.status_code == 200
    assert field in [error["field"] for error in result.json()["errors"] or []]
    for response in (
        client.post(BASE, json={"name": "invalid", "template": payload}),
        client.put(f"{BASE}/existing", json={"template": payload}),
    ):
        assert response.status_code == 422, response.text
        loc = field.replace("[", ".").replace("]", "").split(".")
        assert loc in [[str(part) for part in error["loc"][2:]] for error in response.json()["detail"]]
    assert db.get_chunking_template(name="invalid", owner_user_id="1") is None
    assert json.loads(db.get_chunking_template(name="existing", owner_user_id="1")["template_json"]) == good


def test_learned_templates_validate_before_save(catalog):
    client, db = catalog
    req = {"name": "learned", "save": True, "example_text": "Section 1.2.3\nContent"}
    invalid = client.post(f"{BASE}/learn", json={**req, "classifier": {"priority": "high"}})
    assert invalid.status_code == 422, invalid.text
    assert list(invalid.json()["detail"][0]["loc"][-4:]) == ["chunking", "config", "classifier", "priority"]
    assert db.get_chunking_template(name="learned", owner_user_id="1") is None
    saved = client.post(f"{BASE}/learn", json={**req, "classifier": {"priority": 3}})
    assert saved.status_code == 200, saved.text
    template = saved.json()["template"]
    assert client.post(f"{BASE}/validate", json=template).json()["valid"]
    assert json.loads(db.get_chunking_template(name="learned", owner_user_id="1")["template_json"]) == template


def test_boundary_warning_is_nonfatal(catalog):
    client, _ = catalog
    config = {"hierarchical_template": {"boundaries": [{"pattern": "chapter.*"}]}}
    report = client.post(f"{BASE}/validate", json={"chunking": {"method": "words", "config": config}}).json()
    assert report["valid"] and any("overmatch" in warning for warning in report["warnings"])


def test_match_and_ingestion_use_same_priority_and_stable_ties(catalog):
    client, db = catalog
    # Catalog order (alphabetical) puts lower priority first, followed by equal-priority peers.
    for name, nested, top, size in (
        ("a_lower", 1, None, 1),
        ("b_first", 8, None, 2),
        ("c_tie", 8, None, 3),
        ("d_top", 20, {"media_types": ["document"], "priority": 6}, 4),
        ("e_neutral", 20, {"media_types": ["document"]}, 5),
        ("f_other", 25, {"media_types": ["audio"]}, 6),
    ):
        options = {
            "classifier": {"media_types": ["document"], "priority": nested},
            "hierarchical_template": {"boundaries": []},
            "max_size": size,
        }
        cfg = {"chunking": {"method": "words", "config": options}}
        if top is not None:
            cfg["classifier"] = top
        db.create_chunking_template(name=name, template_json=json.dumps(cfg), user_id="1")
    rows = client.post(f"{BASE}/match", params={"media_type": "document"}).json()["matches"]
    assert [(row["name"], row["priority"]) for row in rows] == [
        ("b_first", 8),
        ("c_tie", 8),
        ("d_top", 6),
        ("a_lower", 1),
        ("e_neutral", 0),
    ]
    form = SimpleNamespace(perform_chunking=True, auto_apply_template=True, media_type="document")
    options = apply_chunking_template_if_any(form, db, {}, owner_user_id="1", TemplateClassifier=TemplateClassifier)
    assert options["max_size"] == 2

@pytest.mark.parametrize("seed", ["", "Unsupported format", "Chapter 2\nPrivate title"])
def test_learning_preview_and_saved_boundary_behavior(catalog, seed):
    client, db = catalog
    request = {"name": "from-example", "example_text": seed, "save": False}
    preview = client.post(f"{BASE}/learn", json=request)
    assert preview.status_code == 200, preview.text
    assert preview.json()["saved"] is False
    assert db.get_chunking_template(name=request["name"], owner_user_id="1") is None
    expected = ["chapter"] if seed.startswith("Chapter") else []
    config = preview.json()["template"]["chunking"]["config"]
    assert [rule["kind"] for rule in config["hierarchical_template"]["boundaries"]] == expected
    saved = client.post(f"{BASE}/learn", json={**request, "save": True})
    assert saved.status_code == 200, saved.text
    assert saved.json()["saved"] is True
    row = db.get_chunking_template(name=request["name"], owner_user_id="1")
    assert json.loads(row["template_json"])["chunking"]["config"] == config
    response = client.post(
        f"{BASE}/apply?include_metadata=true",
        json={"template_name": request["name"], "text": "Chapter 19\nNew body.\nChapter 20\nMore text."},
    )
    assert response.status_code == 200, response.text
    chunks = response.json()["chunks"]
    assert chunks
    assert sum(row["metadata"].get("paragraph_kind") == "chapter" for row in chunks) == (2 if expected else 0)
