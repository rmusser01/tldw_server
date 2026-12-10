"""Real router/SQLite checks for recipe trust boundaries (auth is out of scope)."""

import json
from copy import deepcopy

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from loguru import logger

from tldw_Server_API.app.api.v1.endpoints import prompts
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase

pytestmark = pytest.mark.integration


def recipe(target="system"):
    return {
        "name": "Recipe",
        "prompt_format": "structured",
        "prompt_schema_version": 2,
        "prompt_definition": {
            "schema_version": 2,
            "format": "structured",
            "definition_kind": "single_text_recipe",
            "assembly_config": {
                "assembly_mode": "single_text",
                "target_role": target,
                "render_format": "freeform",
                "block_separator": "",
            },
            "blocks": [
                {
                    "id": "task",
                    "name": "Task",
                    "role": target,
                    "order": 0,
                    "section_key": "task",
                    "content": "Authored text",
                }
            ],
        },
    }


@pytest.fixture
def boundary_client(tmp_path):
    db = PromptsDatabase(tmp_path / "prompts.db", client_id="boundary-test")
    app = FastAPI()
    app.include_router(prompts.router, prefix="/api/v1/prompts")
    app.dependency_overrides[prompts.verify_prompts_user] = lambda: True
    app.dependency_overrides[prompts.get_prompts_db_for_user] = lambda: db
    client = TestClient(app, raise_server_exceptions=False)
    yield client, db
    client.close()
    db.close_connection()


def db_state(db):
    return (
        [dict(row) for row in db.execute_query("SELECT * FROM Prompts ORDER BY id").fetchall()],
        db.get_sync_log_entries(),
    )


@pytest.mark.parametrize("operation", ["create", "update"])
@pytest.mark.parametrize("error_type", [prompts.DatabaseError, RuntimeError])
def test_persistence_failure_logs_frames_without_prompt_values(boundary_client, monkeypatch, operation, error_type):
    client, db = boundary_client
    prompt_id, _, _ = db.add_prompt("Existing", None, None, system_prompt="Keep")

    def failing_database_operation(*args, **kwargs):
        private_value = "PRIVATE_PERSISTENCE_ERROR"
        raise error_type(private_value)

    monkeypatch.setattr(db, "add_prompt" if operation == "create" else "update_prompt_by_id", failing_database_operation)
    messages = []
    sink = logger.add(messages.append, format="{message}", diagnose=True, backtrace=True)
    try:
        payload = recipe()
        response = (
            client.post("/api/v1/prompts", json=payload)
            if operation == "create"
            else client.put(f"/api/v1/prompts/{prompt_id}", json=payload)
        )
    finally:
        logger.remove(sink)

    assert response.status_code == 500
    output = "".join(str(message) for message in messages)
    assert "failing_database_operation" in output
    assert "test_recipe_persistence_boundaries.py:" in output
    assert error_type.__name__ in output
    assert "PRIVATE_PERSISTENCE_ERROR" not in output + response.text
    assert all(message.record["exception"] is None for message in messages)


@pytest.mark.parametrize(
    "identity",
    [
        "v2",
        "future",
        "mistagged",
        "schema_version",
        "definition_kind",
        "assembly_config",
        "assembly_mode",
        "target_role",
        "render_format",
        "section_key",
        "blocks",
        "format",
        "misplaced",
        "misplaced_outer",
        "misplaced_variables",
    ],
)
@pytest.mark.parametrize("operation", ["post", "post_slash", "put", "db_update"])
def test_misplaced_identity_rejected_before_field_dropping(boundary_client, identity, operation):
    client, db = boundary_client
    prompt_id, _, _ = db.add_prompt("Good", None, None, system_prompt="Keep")
    before = db_state(db)
    definition = recipe()["prompt_definition"]
    if identity in {"v2", "future", "mistagged"}:
        definition["schema_version"] = {"v2": 2, "future": 99, "mistagged": 1}[identity]
        misplaced = definition
    elif identity == "misplaced":
        misplaced = {"unknown_wrapper": [definition]}
    elif identity == "misplaced_outer":
        misplaced = {"unknown_wrapper": {"prompt_schema_version": 99}}
    elif identity == "misplaced_variables":
        misplaced = {"variables": {"schema_version": 99}}
    else:
        misplaced = {identity: definition.get(identity, "PRIVATE_RECIPE_BODY")}
    payload = {"name": "New", "system_prompt": "PRIVATE_RECIPE_BODY", **misplaced}
    original = deepcopy(payload)
    messages = []
    sink = logger.add(messages.append, format="{message}")
    try:
        if operation == "db_update":
            with pytest.raises(prompts.InputError, match="^invalid_prompt_definition$"):
                db.update_prompt_by_id(prompt_id, payload)
        else:
            response = (
                client.put(f"/api/v1/prompts/{prompt_id}", json=payload)
                if operation == "put"
                else client.post("/api/v1/prompts/" if operation == "post_slash" else "/api/v1/prompts", json=payload)
            )
            assert response.status_code == 400, response.text
            assert response.json() == {"detail": "invalid_prompt_definition"}
    finally:
        logger.remove(sink)
    assert "PRIVATE_RECIPE_BODY" not in "".join(str(message) for message in messages)
    assert db_state(db) == before
    assert payload == original


def test_authored_identity_words_remain_opaque_legacy_text(boundary_client):
    client, _ = boundary_client
    content = json.dumps(recipe()["prompt_definition"])
    response = client.post("/api/v1/prompts", json={"name": "Authored", "system_prompt": content})
    assert response.status_code == 201, response.text
    assert response.json()["system_prompt"] == content


def test_preview_allows_declared_identity_named_runtime_variable(boundary_client):
    client, db = boundary_client
    payload = recipe()
    payload["prompt_definition"]["variables"] = [{"name": "schema_version", "required": True}]
    payload["prompt_definition"]["blocks"][0].update(content="{{schema_version}}", is_template=True)
    payload["variables"] = {"schema_version": "Preview only"}
    response = client.post("/api/v1/prompts/preview", json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["rendered_text"] == "Preview only"
    assert db_state(db) == ([], [])


@pytest.mark.parametrize("explicit_legacy", [False, True])
@pytest.mark.parametrize("target", ["system", "user"])
@pytest.mark.parametrize(
    "contradiction, expected",
    [
        ("v2", "invalid_recipe_prompt_format"),
        ("v2_no_outer", "invalid_recipe_prompt_format"),
        ("future", "unsupported_schema_version"),
        ("future_no_outer", "unsupported_schema_version"),
        ("malformed", "invalid_prompt_definition"),
        ("mistagged", "invalid_prompt_definition"),
        ("missing_kind", "invalid_prompt_definition"),
        ("runtime_values", "invalid_recipe_runtime_values"),
        ("variable_values", "invalid_recipe_runtime_values"),
        ("resolved_values", "invalid_recipe_runtime_values"),
        ("schema_only_v2", "invalid_prompt_definition"),
        ("schema_only_future", "invalid_prompt_definition"),
        ("v1_outer_v2", "invalid_prompt_definition"),
        ("malformed_v1", "invalid_prompt_definition"),
    ],
)
def test_legacy_preview_rejects_contradictory_identity(
    boundary_client, explicit_legacy, target, contradiction, expected
):
    client, db = boundary_client
    db.add_prompt("Good", None, None, system_prompt="Keep")
    before = db_state(db)
    payload = recipe(target)
    payload.pop("prompt_format")
    if explicit_legacy:
        payload["prompt_format"] = "legacy"
    payload["system_prompt"] = "PRIVATE_FALLBACK_TEXT"
    definition = payload["prompt_definition"]
    definition["blocks"][0]["content"] = "PRIVATE_RECIPE_BODY"
    if contradiction.startswith("future"):
        definition["schema_version"] = 99
    if contradiction.endswith("no_outer"):
        payload.pop("prompt_schema_version")
    if contradiction == "malformed":
        definition["assembly_config"]["target_role"] = {"PRIVATE_RECIPE_BODY": "{hostile}"}
    elif contradiction == "mistagged":
        definition["schema_version"] = 1
        payload["prompt_schema_version"] = 1
    elif contradiction == "missing_kind":
        definition.pop("definition_kind")
    elif contradiction in {"runtime_values", "variable_values", "resolved_values"}:
        definition["blocks"][0][contradiction] = {"PRIVATE_RECIPE_BODY": "{hostile}"}
    elif contradiction.startswith("schema_only"):
        payload["prompt_definition"] = None
        payload["prompt_schema_version"] = 2 if contradiction.endswith("v2") else 99
    elif contradiction in {"v1_outer_v2", "malformed_v1"}:
        definition["blocks"][0].pop("section_key")
        payload["prompt_definition"] = {"schema_version": 1, "blocks": definition["blocks"]}
        if contradiction == "malformed_v1":
            payload["prompt_schema_version"] = 1
            definition["blocks"][0]["role"] = {"PRIVATE_RECIPE_BODY": "{hostile}"}
    payload["variables"] = {"schema_version": "ephemeral", "unused": {"resolved_values": "ephemeral"}}
    original = deepcopy(payload)
    messages = []
    sink = logger.add(messages.append, format="{message}")
    try:
        response = client.post("/api/v1/prompts/preview", json=payload)
    finally:
        logger.remove(sink)
    assert response.status_code == 400, response.text
    assert response.json() == {"detail": expected}
    assert "PRIVATE_" not in response.text + "".join(str(message) for message in messages)
    assert db_state(db) == before
    assert payload == original


@pytest.mark.parametrize("mode", ["default", "legacy", "legacy_null", "legacy_v1", "structured_v1", "structured_v2"])
@pytest.mark.parametrize("target", ["system", "user"])
def test_preview_compatible_envelopes_keep_exact_output_and_ephemeral_values(boundary_client, mode, target):
    client, db = boundary_client
    db.add_prompt("Good", None, None, system_prompt="Keep")
    before = db_state(db)
    authored = '{"schema_version": 99, "runtime_values": "opaque"}'
    payload = {
        f"{target}_prompt": authored,
        "variables": {"schema_version": "One", "runtime_values": "Two", "unused": {"resolved_values": "ephemeral"}},
    }
    expected_text = authored
    if mode != "default":
        payload["prompt_format"] = "structured" if mode.startswith("structured") else "legacy"
    if mode == "legacy_null":
        payload.update(prompt_schema_version=None, prompt_definition=None)
    elif mode == "legacy_v1":
        payload["prompt_schema_version"] = 1
    elif mode.startswith("structured"):
        definition = recipe(target)["prompt_definition"]
        if mode == "structured_v1":
            definition["blocks"][0].pop("section_key")
            definition = {"schema_version": 1, "blocks": definition["blocks"]}
        definition["variables"] = [{"name": name, "required": True} for name in ("schema_version", "runtime_values")]
        definition["blocks"][0].update(content="{{schema_version}} {{runtime_values}}", is_template=True)
        payload.update(prompt_schema_version=definition["schema_version"], prompt_definition=definition)
        expected_text = "One Two"
    original = deepcopy(payload)
    response = client.post("/api/v1/prompts/preview", json=payload)
    assert response.status_code == 200, response.text
    expected = {
        "prompt_format": "structured" if mode.startswith("structured") else "legacy",
        "prompt_schema_version": payload.get("prompt_schema_version") if mode.startswith("structured") else None,
        "assembled_messages": [{"role": target, "content": expected_text}],
        "legacy_system_prompt": expected_text if target == "system" else "",
        "legacy_user_prompt": expected_text if target == "user" else "",
    }
    if mode == "structured_v2":
        expected.update(assembled_messages=[], rendered_text=expected_text)
    assert response.json() == expected
    assert db_state(db) == before
    assert payload == original


@pytest.mark.parametrize("outer_version", [2, 99])
@pytest.mark.parametrize("inner_error", ["duplicate_id", "invalid_role", "implicit_v1", "json_definition"])
@pytest.mark.parametrize("operation", ["post", "put", "preview", "db_add", "db_overwrite", "db_update"])
def test_outer_identity_mismatch_precedes_private_inner_v1_errors(
    boundary_client, outer_version, inner_error, operation
):
    client, db = boundary_client
    prompt_id, _, _ = db.add_prompt("Good", None, None, system_prompt="Keep")
    before = db_state(db)
    block = {"id": "PRIVATE_BLOCK_NAME", "name": "N", "role": "system", "content": "PRIVATE_RECIPE_BODY", "order": 0}
    definition = {"schema_version": 1, "blocks": [block, deepcopy(block)]}
    if inner_error == "invalid_role":
        definition["blocks"] = [{**block, "role": {"PRIVATE_RECIPE_BODY": "PRIVATE_BLOCK_NAME"}}]
    elif inner_error == "implicit_v1":
        definition.pop("schema_version")
    if inner_error == "json_definition":
        definition = json.dumps(definition)
    payload = {
        "name": "Good" if operation == "db_overwrite" else "New",
        "prompt_format": "structured",
        "prompt_schema_version": outer_version,
        "prompt_definition": definition,
    }
    original = deepcopy(payload)
    messages = []
    sink = logger.add(messages.append, format="{message}")
    try:
        if operation.startswith("db_"):
            with pytest.raises(prompts.InputError) as caught:
                if operation == "db_update":
                    db.update_prompt_by_id(prompt_id, payload)
                else:
                    db.add_prompt(author=None, details=None, overwrite=operation == "db_overwrite", **payload)
            error = str(caught.value)
        else:
            response = (
                client.put(f"/api/v1/prompts/{prompt_id}", json=payload)
                if operation == "put"
                else client.post(
                    "/api/v1/prompts/preview" if operation == "preview" else "/api/v1/prompts", json=payload
                )
            )
            assert response.status_code == 400, response.text
            error = response.json()["detail"]
        assert error in {
            "prompt_schema_version must match prompt_definition.schema_version.",
            "invalid_prompt_definition",
        }
    finally:
        logger.remove(sink)
    for sentinel in ("PRIVATE_BLOCK_NAME", "PRIVATE_RECIPE_BODY"):
        assert sentinel not in error + "".join(str(message) for message in messages)
    assert db_state(db) == before
    assert payload == original


@pytest.mark.parametrize("path", ["", "/", "/preview", "/create", "/import"])
@pytest.mark.parametrize(
    "shape", ["array", "nested_array", "scalar", "stringified", "number", "null", "malformed_batch", "malformed_item"]
)
def test_malformed_root_shapes_are_content_free_before_request_models(boundary_client, path, shape):
    client, db = boundary_client
    db.add_prompt("Good", None, None, system_prompt="Keep")
    before = db_state(db)
    payload = recipe()
    payload["prompt_definition"]["blocks"][0]["content"] = "PRIVATE_RECIPE_BODY"
    payload = {
        "array": [payload],
        "nested_array": [[payload]],
        "scalar": "PRIVATE_RECIPE_BODY",
        "stringified": json.dumps(payload),
        "number": 42,
        "null": None,
        "malformed_batch": {"prompts": payload},
        "malformed_item": {"prompts": [{"name": "Earlier", "content": "Never commit"}, [payload]]},
    }[shape]
    messages = []
    sink = logger.add(messages.append, format="{message}")
    try:
        response = client.post(
            "/api/v1/prompts" + path, content=json.dumps(payload), headers={"Content-Type": "application/json"}
        )
    finally:
        logger.remove(sink)
    assert response.status_code == 400, response.text
    assert response.json()["detail"] in {"invalid_prompt_definition", "structured_prompt_not_supported_on_legacy_route"}
    assert "PRIVATE_RECIPE_BODY" not in response.text + "".join(str(message) for message in messages)
    assert db_state(db) == before


@pytest.mark.parametrize(
    "invalid_item",
    [
        {"name": "Missing details"},
        {"name": "Null details", "content": None, "details": None},
        {"name": " \t ", "content": "Has content"},
    ],
)
def test_invalid_legacy_import_leaves_prompts_and_sync_log_intact(boundary_client, invalid_item):
    client, db = boundary_client
    db.add_prompt("Existing", None, "Keep its details")
    original = db_state(db)
    batch = {"prompts": [{"name": "Earlier", "content": "Valid", "keywords": ["tag"]}, invalid_item]}

    for _ in range(2):
        response = client.post("/api/v1/prompts/import", json=batch)
        assert response.status_code == 400, response.text
        assert db_state(db) == original


def test_legacy_import_preserves_empty_details_and_duplicate_results(boundary_client):
    client, _ = boundary_client
    url = "/api/v1/prompts/import"
    row = {"name": "  Repeated  ", "details": "", "content": "Fallback"}
    batch = {"prompts": [row, row]}

    imported = client.post(url, json=batch)
    assert imported.status_code == 200, imported.text
    ids = imported.json()["prompt_ids"]
    assert len(ids) == 2
    assert imported.json() == {"imported": 2, "failed": 0, "skipped": 0, "prompt_ids": ids}
    prompts = [client.get(f"/api/v1/prompts/{prompt_id}").json() for prompt_id in ids]
    assert [(prompt["name"], prompt["details"]) for prompt in prompts] == [
        ("Repeated", ""), ("duplicate 1 - Repeated", ""),
    ]
    skipped = client.post(url, json={**batch, "skip_duplicates": True})
    assert skipped.status_code == 200, skipped.text
    assert skipped.json() == {"imported": 0, "failed": 0, "skipped": 2, "prompt_ids": []}


@pytest.mark.parametrize(
    "identity",
    ["v2", "future", "mistagged", "kind_only", "version_only", "json_definition", "config_only", "format_only"],
)
def test_legacy_import_rejects_entire_structured_batch_before_mutation(boundary_client, identity):
    client, db = boundary_client
    db.add_prompt("Existing", None, None, system_prompt="Keep")
    before = db_state(db)
    item = {**recipe(), "content": "Details", "system_prompt": "FILLED_INSTANCE_SENTINEL"}
    if identity == "future":
        item["prompt_schema_version"] = item["prompt_definition"]["schema_version"] = 99
    elif identity == "mistagged":
        item["prompt_schema_version"] = item["prompt_definition"]["schema_version"] = 1
    elif identity == "kind_only":
        item = {"name": "Recipe", "content": "Details", "definition_kind": "single_text_recipe"}
    elif identity == "version_only":
        item = {"name": "Recipe", "content": "Details", "prompt_schema_version": 99}
    elif identity == "config_only":
        item = {"name": "Recipe", "content": "Details", "assembly_config": {"assembly_mode": "single_text"}}
    elif identity == "format_only":
        item = {"name": "Recipe", "content": "Details", "format": "structured"}
    elif identity == "json_definition":
        item["prompt_definition"] = json.dumps(item["prompt_definition"])
    body = {"prompts": [{"name": "Earlier item", "content": "Never partially import"}, item]}
    original = deepcopy(body)
    response = client.post("/api/v1/prompts/import", json=body)
    assert response.status_code == 400, response.text
    assert response.json() == {"detail": "structured_prompt_not_supported_on_legacy_route"}
    assert db_state(db) == before
    assert body == original


def test_legacy_import_rejects_an_exported_multiblock_prompt(boundary_client):
    client, db = boundary_client
    payload = {**recipe(), "details": "Structured example"}
    blocks = payload["prompt_definition"]["blocks"]
    blocks.append({**blocks[0], "id": "context", "order": 1, "section_key": "context", "content": "Context"})
    saved = client.post("/api/v1/prompts", json=payload)
    assert saved.status_code == 201, saved.text
    detail = client.get(f"/api/v1/prompts/{saved.json()['id']}").json()
    assert detail["prompt_definition"]["blocks"] == saved.json()["prompt_definition"]["blocks"]
    assert len(detail["prompt_definition"]["blocks"]) == 2
    before = db_state(db)

    response = client.post("/api/v1/prompts/import", json={"prompts": [
        {"name": "Valid legacy item", "content": "Earlier"},
        {**detail, "name": "Imported copy"},
    ]})
    assert response.status_code == 400, response.text
    assert response.json() == {"detail": "structured_prompt_not_supported_on_legacy_route"}
    assert db_state(db) == before


@pytest.mark.parametrize(
    "marker",
    [
        "section_key",
        "assembly_mode",
        "target_role",
        "render_format",
        "definition_kind",
        "prompt_schema_version",
        "prompt_definition",
        "prompt_format",
    ],
)
@pytest.mark.parametrize("value", ["SECRET_KEY", {"secret": "SECRET_KEY"}, ["SECRET_KEY"]])
@pytest.mark.parametrize("operation", ["create", "update", "preview"])
def test_recipe_marker_errors_are_content_free_and_never_500(boundary_client, marker, value, operation):
    client, db = boundary_client
    prompt_id, _, _ = db.add_prompt("Good", None, None, system_prompt="Keep")
    before = db_state(db)
    payload = recipe()
    definition = payload["prompt_definition"]
    definition["schema_version"] = payload["prompt_schema_version"] = 1
    definition.pop("definition_kind")
    definition["assembly_config"] = {}
    definition["blocks"][0].pop("section_key")
    if marker == "section_key":
        definition["blocks"][0][marker] = value
    elif marker == "definition_kind":
        definition[marker] = value
    else:
        definition["assembly_config"][marker] = value
    messages = []
    sink = logger.add(messages.append, format="{message}")
    try:
        if operation == "update":
            response = client.put(f"/api/v1/prompts/{prompt_id}", json=payload)
        else:
            response = client.post(
                "/api/v1/prompts/preview" if operation == "preview" else "/api/v1/prompts", json=payload
            )
    finally:
        logger.remove(sink)
    assert response.status_code == 400, response.text
    assert response.json()["detail"] == "invalid_prompt_definition"
    assert "SECRET_KEY" not in response.text
    assert "SECRET_KEY" not in "".join(str(message) for message in messages)
    assert db_state(db) == before


@pytest.mark.parametrize("identity", ["v2", "future", "mistagged", "json_definition"])
def test_legacy_create_rejects_structured_identity_without_echoing_input(boundary_client, identity):
    client, db = boundary_client
    payload = recipe()
    payload["prompt_definition"]["blocks"][0]["content"] = "SECRET_KEY"
    if identity in {"future", "mistagged"}:
        payload["prompt_schema_version"] = payload["prompt_definition"]["schema_version"] = (
            99 if identity == "future" else 1
        )
    if identity == "json_definition":
        payload["prompt_definition"] = json.dumps(payload["prompt_definition"])
    before = db_state(db)
    response = client.post("/api/v1/prompts/create", json=payload)
    assert response.status_code == 400, response.text
    assert response.json() == {"detail": "structured_prompt_not_supported_on_legacy_route"}
    assert "SECRET_KEY" not in response.text
    assert db_state(db) == before


@pytest.mark.parametrize("field", ["prompt_schema_version", "prompt_format", "prompt_definition"])
@pytest.mark.parametrize("path", ["/api/v1/prompts", "/api/v1/prompts/preview"])
def test_recipe_envelope_model_errors_do_not_echo_input(boundary_client, field, path):
    client, db = boundary_client
    payload = recipe()
    payload[field] = ["SECRET_KEY"]
    response = client.post(path, json=payload)
    assert response.status_code == 400, response.text
    assert "SECRET_KEY" not in response.text
    assert db_state(db) == ([], [])


def sized_recipe(target, size):
    payload = recipe(target)
    block = payload["prompt_definition"]["blocks"][0]
    payload["prompt_definition"]["blocks"] = [
        {**block, "id": f"block{i}", "section_key": f"block{i}", "order": i, "content": "x" * min(20000, size - offset)}
        for i, offset in enumerate(range(0, size, 20000))
    ]
    return payload


@pytest.mark.parametrize("target", ["system", "user"])
@pytest.mark.parametrize("size", [40002, 100000])
def test_large_recipe_snapshot_roundtrip_create_get_put_preview(boundary_client, target, size):
    client, db = boundary_client
    payload = sized_recipe(target, size)
    created = client.post("/api/v1/prompts", json=payload)
    assert created.status_code == 201, created.text
    record = created.json()
    field = f"{target}_prompt"
    assert record[field] == "x" * size
    fetched = client.get(f"/api/v1/prompts/{record['id']}")
    assert fetched.json()[field] == record[field]
    updated = client.put(f"/api/v1/prompts/{record['id']}", json=record)
    assert updated.status_code == 200, updated.text
    assert updated.json()[field] == record[field]
    before = db_state(db)
    preview = client.post("/api/v1/prompts/preview", json=updated.json())
    assert preview.status_code == 200, preview.text
    assert preview.json()["rendered_text"] == record[field]
    assert db_state(db) == before


@pytest.mark.parametrize("target", ["system", "user"])
@pytest.mark.parametrize("operation", ["create", "update", "preview"])
@pytest.mark.parametrize("overflow", ["derived", "supplied", "wrong_type"])
def test_recipe_snapshot_overflow_and_types_are_sanitized_without_mutation(
    boundary_client, target, operation, overflow
):
    client, db = boundary_client
    prompt_id, _, _ = db.add_prompt("Good", None, None, system_prompt="Keep")
    before = db_state(db)
    payload = sized_recipe(target, 100001 if overflow == "derived" else 20001)
    if overflow != "derived":
        payload[f"{target}_prompt"] = ("SECRET_KEY" + "x" * 100000) if overflow == "supplied" else ["SECRET_KEY"]
    messages = []
    sink = logger.add(messages.append, format="{message}")
    try:
        response = (
            client.put(f"/api/v1/prompts/{prompt_id}", json=payload)
            if operation == "update"
            else client.post("/api/v1/prompts/preview" if operation == "preview" else "/api/v1/prompts", json=payload)
        )
    finally:
        logger.remove(sink)
    assert response.status_code == 400, response.text
    assert "SECRET_KEY" not in response.text + "".join(str(message) for message in messages)
    assert db_state(db) == before


@pytest.mark.parametrize("target", ["system", "user"])
@pytest.mark.parametrize("kind", ["legacy", "v1"])
@pytest.mark.parametrize("size", [20000, 20001])
@pytest.mark.parametrize("operation", ["create", "update", "preview"])
def test_old_text_request_limit_preserved_and_sanitized(boundary_client, target, kind, size, operation):
    client, db = boundary_client
    prompt_id, _, _ = db.add_prompt("Good", None, None, system_prompt="Keep")
    before = db_state(db)
    payload = {"name": "New", f"{target}_prompt": "SECRET_KEY" + "x" * (size - 10)}
    if kind == "v1":
        payload.update(
            prompt_format="structured",
            prompt_schema_version=1,
            prompt_definition={
                "schema_version": 1,
                "format": "structured",
                "blocks": [{"id": "task", "name": "Task", "role": target, "content": "Authored", "order": 0}],
            },
        )
    response = (
        client.put(f"/api/v1/prompts/{prompt_id}", json=payload)
        if operation == "update"
        else client.post("/api/v1/prompts/preview" if operation == "preview" else "/api/v1/prompts", json=payload)
    )
    if size == 20000:
        assert response.status_code == (201 if operation == "create" else 200), response.text
    else:
        assert response.status_code == 400, response.text
        assert "SECRET_KEY" not in response.text
        assert db_state(db) == before


@pytest.mark.parametrize("target", ["system", "user"])
@pytest.mark.parametrize("operation", ["create", "overwrite", "update"])
@pytest.mark.parametrize("kind", ["legacy", "v1", "v2"])
def test_direct_db_text_limit_rejection_preserves_record(boundary_client, target, operation, kind):
    _, db = boundary_client
    prompt_id, _, _ = db.add_prompt("Good", None, None, system_prompt="Keep")
    before = db_state(db)
    payload = {f"{target}_prompt": "SECRET_KEY" + "x" * (100000 if kind == "v2" else 20000)}
    if kind != "legacy":
        structured = recipe(target)
        if kind == "v1":
            structured["prompt_schema_version"] = 1
            structured["prompt_definition"] = {"schema_version": 1, "format": "structured", "blocks": []}
        payload.update({key: value for key, value in structured.items() if key != "name"})
    with pytest.raises(prompts.InputError, match="^invalid_prompt_text$"):
        if operation == "update":
            db.update_prompt_by_id(prompt_id, payload)
        else:
            db.add_prompt(
                "Good" if operation == "overwrite" else "New", None, None, overwrite=operation == "overwrite", **payload
            )
    assert db_state(db) == before


@pytest.mark.parametrize("target", ["system", "user"])
def test_v1_derived_snapshot_above_request_bound_remains_compatible(boundary_client, target):
    client, _ = boundary_client
    payload = sized_recipe(target, 40000)
    payload["prompt_schema_version"] = payload["prompt_definition"]["schema_version"] = 1
    payload["prompt_definition"].pop("definition_kind")
    payload["prompt_definition"]["assembly_config"] = {"block_separator": ""}
    for block in payload["prompt_definition"]["blocks"]:
        block.pop("section_key")
    created = client.post("/api/v1/prompts", json=payload)
    assert created.status_code == 201, created.text
    assert created.json()[f"{target}_prompt"] == "x" * 40000
    updated = client.put(f"/api/v1/prompts/{created.json()['id']}", json=payload)
    assert updated.status_code == 200, updated.text
    assert updated.json()[f"{target}_prompt"] == "x" * 40000


def test_openapi_transport_bounds_match_centralized_recipe_snapshot_limit(boundary_client):
    from tldw_Server_API.app.core.Prompt_Management.structured_prompts.models import SINGLE_TEXT_RECIPE_LIMITS

    client, _ = boundary_client
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    for name in ("PromptCreate", "PromptResponse", "StructuredPromptPreviewRequest"):
        for field in ("system_prompt", "user_prompt"):
            text_schema = next(item for item in schemas[name]["properties"][field]["anyOf"] if item["type"] == "string")
            assert text_schema["maxLength"] == SINGLE_TEXT_RECIPE_LIMITS["max_rendered_output_length"]
