"""Reuse model discovery across FastAPI's passes for one OpenAPI document."""

from __future__ import annotations

from functools import cache
from types import FunctionType
from typing import Any

from fastapi.openapi import utils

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


def get_openapi(**options: Any) -> dict[str, Any]:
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
    local["get_model_fields"] = fields
    for name in _TRAVERSAL:
        local[name] = _bind(local[name], local)
    api["get_flat_models_from_fields"] = local["get_flat_models_from_fields"]
    api["get_definitions"] = local["get_definitions"]
    try:
        return _bind(generate, api)(**options)
    finally:
        # The recursive functions reference their namespace. Release the
        # adapters immediately, even on error or when cyclic GC is deferred.
        fields.cache_clear()
        local.clear()
