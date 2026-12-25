"""Verify OCR access and public discovery failures on the mounted router."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints.ocr import router
from tldw_Server_API.app.core.AuthNZ.permissions import SYSTEM_CONFIGURE
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import registry
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends import (
    chatllm_ocr,
    llamacpp_ocr,
    points_reader,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import mineru_adapter
from tldw_Server_API.app.core.Utils import Utils

pytestmark = pytest.mark.integration
PRELOAD = "/api/v1/ocr/points/preload"


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[auth_deps.check_rate_limit] = lambda: None
    with TestClient(app) as api:
        yield api


def _authenticate(client, *, admin=False, single=False):
    principal = AuthPrincipal(
        kind="user",
        subject="single_user" if single else "user:42",
        user_id=1 if single else 42,
        roles=["admin" if admin else "user"],
        permissions=[SYSTEM_CONFIGURE] if admin else [],
        is_admin=admin,
        org_ids=[],
        team_ids=[],
    )
    client.app.dependency_overrides[auth_deps.get_request_user] = lambda: principal
    client.app.dependency_overrides[auth_deps.get_auth_principal] = lambda: principal


@pytest.fixture
def loads(monkeypatch):
    calls = []

    def load():
        calls.append("load")

    monkeypatch.setattr(points_reader, "_load_transformers", load)
    return calls


def test_anonymous_cannot_preload(client, loads):
    assert client.post(PRELOAD).status_code in (401, 403)
    assert not loads


def test_regular_user_cannot_preload(client, loads):
    _authenticate(client)
    assert client.post(PRELOAD).status_code == 403
    assert not loads


@pytest.mark.parametrize("single", [False, True])
def test_administrators_can_preload(client, loads, single):
    _authenticate(client, admin=True, single=single)
    response = client.post(PRELOAD)
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "mode": "transformers"}
    assert loads == ["load"]


def test_preload_reuses_the_worker_model(client, monkeypatch):
    _authenticate(client, admin=True)
    resources = [object(), object(), object()]
    for attr, resource in zip(("_TF_MODEL", "_TF_TOKENIZER", "_TF_IMAGE_PROCESSOR"), resources, strict=True):
        monkeypatch.setattr(points_reader, attr, resource)
    for _ in range(2):
        assert client.post(PRELOAD).json() == {"status": "ok", "mode": "transformers"}
    assert points_reader._load_transformers() == tuple(resources)


def test_ordinary_discovery_sanitizes_independent_failures(client, monkeypatch):
    _authenticate(client)
    sentinel = "/private/ocr-test token=secret-example"
    logged = []

    def broken(*_args):
        raise RuntimeError(sentinel)

    monkeypatch.setattr(
        registry,
        "list_backends",
        lambda: {
            "tesseract": {"available": True},
            "llamacpp": {"available": False},
            "chatllm": {"available": True},
        },
    )
    monkeypatch.setattr(mineru_adapter, "describe_mineru_backend", broken)
    for cls in (llamacpp_ocr.LlamaCppOCRBackend, chatllm_ocr.ChatLLMOCRBackend):
        monkeypatch.setattr(cls, "describe", broken)

    sink = Utils.logging.add(logged.append, format="{message}", level="DEBUG")
    try:
        response = client.get("/api/v1/ocr/backends")
    finally:
        Utils.logging.remove(sink)
    assert response.status_code == 200
    payload = response.json()
    assert payload["tesseract"]["available"] is True
    for key, available in [("mineru", False), ("llamacpp", False), ("chatllm", True)]:
        assert payload[key]["available"] is available
        assert payload[key]["error"].lower() == f"{key} backend discovery failed"
        assert key in str(logged).lower()
    for fragment in sentinel.split():
        assert fragment not in response.text and fragment not in str(logged)
    assert all(entry.record["exception"] is None for entry in logged if "backend discovery failed" in entry)
