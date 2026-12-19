"""Bound the synchronous Pydantic work in large OpenAPI builds."""

from __future__ import annotations

import weakref

import pytest
from fastapi import FastAPI
from fastapi._compat import v2
from fastapi.openapi import utils
from pydantic import BaseModel, Field, create_model

from tldw_Server_API.app.services.openapi_generation import get_openapi

pytestmark = pytest.mark.unit


class Entry(BaseModel):
    """Keep an aliased schema reference shared by many routes."""

    name: str = Field(alias="displayName")


@pytest.mark.parametrize("with_models", [False, True])
def test_large_documents_bound_each_dump_and_preserve_native_output(monkeypatch, with_models):
    """Exercise uneven final batches and documents without a components block."""
    app = FastAPI()

    def endpoint():
        return {}

    for i in range(265):
        model = create_model(f"Result{i}", item=(Entry, ...)) if with_models else None
        app.add_api_route(f"/items/{i}", endpoint, methods=["GET"], response_model=model)
    options = {
        "title": "Batch test",
        "version": "1",
        "routes": app.routes,
        "description": "Retain metadata",
        "tags": [{"name": "example", "description": "Example"}],
        "servers": [{"url": "https://example.org"}],
    }
    expected = utils.get_openapi(**options)
    dump = utils.OpenAPI.model_dump
    sizes = []

    def observe(document, **kwargs):
        schemas = document.components.schemas if document.components else {}
        sizes.append((len(document.paths or {}), len(schemas or {})))
        return dump(document, **kwargs)

    monkeypatch.setattr(utils.OpenAPI, "model_dump", observe)
    assert get_openapi(**options) == expected  # nosec B101 -- Include all paths, components and metadata.
    assert sizes and max(max(pair) for pair in sizes) <= 128  # nosec B101 -- No full-document dump.


def test_discovery_cache_is_released_before_validation(monkeypatch):
    """Do not keep all discovery adapters alive while building the output models."""
    app = FastAPI()

    @app.get("/entry", response_model=Entry)
    def read():
        return {}

    class Fields(list):
        pass

    refs = []
    discover = v2.get_model_fields
    original_init = utils.OpenAPI.__init__

    def observe(model):
        fields = Fields(discover(model))
        refs.append(weakref.ref(fields))
        return fields

    def validate(document, **kwargs):
        assert refs and all(ref() is None for ref in refs)  # nosec B101 -- No retained discovery lists.
        original_init(document, **kwargs)

    monkeypatch.setattr(v2, "get_model_fields", observe)
    monkeypatch.setattr(utils.OpenAPI, "__init__", validate)
    get_openapi(title="Release", version="1", routes=app.routes)


def test_custom_generator_preserves_the_original_document(monkeypatch: pytest.MonkeyPatch) -> None:
    """The application adds metadata to the generator's document in place."""
    document = {"openapi": "3.1.0"}
    monkeypatch.setattr(utils, "get_openapi", lambda **options: document)
    assert get_openapi(title="Custom", version="1", routes=[]) is document


def test_custom_generator_rejects_non_dictionary_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject invalid overrides before the application tries to update the schema."""
    monkeypatch.setattr(utils, "get_openapi", lambda **options: [])
    with pytest.raises(TypeError, match="OpenAPI generator must return a dictionary"):
        get_openapi(title="Custom", version="1", routes=[])
