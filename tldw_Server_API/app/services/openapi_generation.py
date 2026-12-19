"""Reuse FastAPI model discovery and bound validation work for large documents."""

from __future__ import annotations

from functools import cache
from itertools import islice
from types import FunctionType
from typing import Any

from fastapi.openapi import utils
from fastapi.openapi.models import Components

# Keep a single Pydantic dump well below the size of the server's route and
# schema maps. The Rust serializer holds the GIL for the duration of a dump.
_BATCH_SIZE = 128

# These functions call each other by module name, including recursive models.
# They must all see the same local lookup, while each pass keeps its own set
# of known models and FastAPI still produces its usual input/output schemas.
_TRAVERSAL = (
    "get_flat_models_from_fields",
    "get_flat_models_from_field",
    "get_flat_models_from_annotation",
    "get_flat_models_from_model",
    "get_definitions",
)


def _bind(function: FunctionType, namespace: dict[str, Any]) -> FunctionType:
    """Run the installed FastAPI implementation with private module bindings."""
    bound = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


def _validate_document(**data: Any) -> utils.OpenAPI | dict[str, Any]:
    """Use the native OpenAPI model for metadata and for each bounded map.

    FastAPI passes this result to jsonable_encoder with by_alias and
    exclude_none enabled. Its BaseModel branch performs the same JSON dump
    before recursively encoding the resulting dictionary. Keep those options
    and let FastAPI perform the final encoding of the assembled dictionary.
    """
    paths = data.get("paths") or {}
    components = data.get("components") or {}
    schemas = components.get("schemas") or {}
    if max(len(paths), len(schemas)) <= _BATCH_SIZE:
        return utils.OpenAPI(**data)

    # Keep the original key order and validate the remaining metadata once.
    data["paths"] = {}
    if schemas:
        data["components"] = {**components, "schemas": {}}
    header = utils.OpenAPI(**data)
    output = header.model_dump(mode="json", by_alias=True, exclude_none=True)
    for name, entries in (("paths", paths), ("components", schemas)):
        items = iter(entries.items())
        while batch := dict(islice(items, _BATCH_SIZE)):
            if name == "paths":
                part = utils.OpenAPI(openapi=header.openapi, info=header.info, paths=batch)
            else:
                part = utils.OpenAPI(openapi=header.openapi, info=header.info, components=Components(schemas=batch))
            rendered = part.model_dump(mode="json", by_alias=True, exclude_none=True)
            if name == "paths":
                output["paths"].update(rendered["paths"])
            else:
                output["components"]["schemas"].update(rendered["components"]["schemas"])
    return output


def get_openapi(**options: Any) -> dict[str, Any]:
    """Return the mutable schema that the server enriches with metadata."""
    document = _generate_document(options)
    if not isinstance(document, dict):
        raise TypeError("OpenAPI generator must return a dictionary")
    return document


def _generate_document(options: dict[str, Any]) -> object:
    """Build the schema without sharing mutable fields or patching FastAPI globals.

    FastAPI walks the model graph for naming, validation and serialization.
    Each walk normally constructs fresh Pydantic adapters for every field.
    FastAPI has no per-build discovery hook, so bind only the traversal and
    its entry point to shallow copies of their own module namespaces. If the
    installed implementation differs, leave its generator in control.
    """
    generate = utils.get_openapi
    api = vars(utils).copy()
    traversal = api.get("get_flat_models_from_fields")
    if not isinstance(generate, FunctionType) or generate.__globals__ is not vars(utils):
        return generate(**options)
    if not isinstance(traversal, FunctionType):
        return generate(**options)

    source = traversal.__globals__
    local = source.copy()
    discover = local.get("get_model_fields")
    if (
        not callable(discover)
        or api.get("get_definitions") is not local.get("get_definitions")
        or any(
            not isinstance(local.get(name), FunctionType) or local[name].__globals__ is not source
            for name in _TRAVERSAL
        )
    ):
        return generate(**options)

    fields = cache(discover)

    def build_document(**data: Any) -> utils.OpenAPI | dict[str, Any]:
        # All three discovery passes have finished. Drop their adapters
        # before the collector has to scan the output models as well.
        fields.cache_clear()
        return _validate_document(**data)

    local["get_model_fields"] = fields
    for name in _TRAVERSAL:
        local[name] = _bind(local[name], local)
    api["get_flat_models_from_fields"] = local["get_flat_models_from_fields"]
    api["get_definitions"] = local["get_definitions"]
    api["OpenAPI"] = build_document
    try:
        return _bind(generate, api)(**options)
    finally:
        # The recursive functions reference their namespace. Release the
        # adapters immediately, even on error or when cyclic GC is deferred.
        fields.cache_clear()
        local.clear()
