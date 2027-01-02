# chunking_templates.py
"""
API endpoints for managing chunking templates.
"""

import contextlib
import json
import os
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Optional, TypeAlias

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from loguru import logger
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user

# Dependencies for user-specific database access
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.schemas.chunking_templates_schemas import (
    ApplyTemplateRequest,
    ApplyTemplateResponse,
    ChunkingTemplateCreate,
    ChunkingTemplateListResponse,
    ChunkingTemplateResponse,
    ChunkingTemplateUpdate,
    TemplateConfig,
    TemplateValidationError,
    TemplateValidationResponse,
)
from tldw_Server_API.app.api.v1.utils import chunking_execution
from tldw_Server_API.app.core.Chunking.exceptions import ChunkingError
from tldw_Server_API.app.core.Chunking.templates import TemplateClassifier, TemplateLearner
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError, InputError, TemplateNameConflict
from tldw_Server_API.app.core.DB_Management.media_db.repositories.chunking_templates import (
    CREATE,
    DELETE,
    GET,
    LIST,
    METHODS,
    UPDATE,
    BuiltinTemplate,
    ChunkingTemplateStore,
)
from tldw_Server_API.app.core.Utils.pydantic_compat import model_dump_compat

# FastAPI injects Response by its concrete class. Direct callers can omit it.
if TYPE_CHECKING:
    _TemplateResponse: TypeAlias = Response | None
else:
    _TemplateResponse = Response

router = APIRouter(prefix="/chunking/templates", tags=["chunking-templates"])

# In-memory fallback store for environments where DB methods are unavailable
# Structure: { user_id: { template_name: record_dict } }
_FALLBACK_TEMPLATES: dict[str, dict[str, dict[str, Any]]] = {}

_CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS = (
    DatabaseError,
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    json.JSONDecodeError,
)

def _resolve_owner(requested_user_id: Any, current_user: Any) -> str:
    """Return the owner id to use, refusing to act for another user.

    `user_id` reaches these handlers from the request -- a query parameter when
    listing, a body field when creating. Both must resolve to the caller: a
    listing that trusts it reads another user's templates, and a create that
    trusts it stamps a row with someone else's name. Called directly rather
    than through FastAPI the unfilled default is a `Query` object, so the
    request value is recognised by type rather than by identity.
    """
    caller = str(getattr(current_user, 'id', '') or '').strip()
    if not caller:
        raise HTTPException(status_code=401, detail="Authenticated template owner required")
    requested = requested_user_id if isinstance(requested_user_id, str) else None
    if requested is not None and requested != caller:
        raise HTTPException(
            status_code=403,
            detail="Cannot act on another user's chunking templates",
        )
    return caller


def _db_class_str(db: Any) -> str:
    try:
        return f"{db.__class__.__module__}.{db.__class__.__name__}"
    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS:
        return str(type(db))

def _emit_db_capability_headers(response: Response, db: Any, missing: list[str]) -> None:
    if not isinstance(response, Response):
        return
    try:
        response.headers["X-Template-DB-Class"] = _db_class_str(db)
        if missing:
            response.headers["X-Template-DB-Capability"] = "fallback"
            response.headers["X-Template-DB-Missing"] = ",".join(missing)
            response.headers["X-Template-DB-Hint"] = (
                "Use a native media DB session that implements chunking-template methods."
            )
            logger.warning(
                f"Chunking Templates DB missing methods {missing} on {response.headers.get('X-Template-DB-Class')} - "
                "using in-memory fallback; hint: use a native media DB session"
            )
        else:
            response.headers["X-Template-DB-Capability"] = "native"
    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS:
        pass


@router.get("/diagnostics")
async def diagnostics(
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user),
    response: _TemplateResponse = None,
):
    """Diagnostics for chunking templates backend capabilities."""
    missing = [method for method in METHODS if not callable(getattr(db, method, None))]
    if response is not None:
        _emit_db_capability_headers(response, db, missing)
        _set_db_capability_gauge(response)
    return {
        "db_class": _db_class_str(db),
        "capability": "native" if not missing else "fallback",
        "missing_methods": missing,
        "fallback_enabled": _fallback_allowed(),
        "hint": "Use a native media DB session that implements chunking-template methods.",
    }

# Observability helpers (no-op fallbacks)
try:
    from tldw_Server_API.app.core.Metrics import increment_counter, set_gauge
except ImportError:  # pragma: no cover - safety
    def increment_counter(*args, **kwargs):
        return None
    def set_gauge(*args, **kwargs):
        return None

def _fallback_allowed() -> bool:
    val = str(os.getenv("CHUNKING_TEMPLATES_FALLBACK_ENABLED", "1")).lower()
    return val in ("1", "true", "yes")

def _set_db_capability_gauge(response: Response) -> None:
    try:
        cap = (response.headers.get("X-Template-DB-Capability") or "native").lower()
        set_gauge("chunking_templates_db_capability", 1.0 if cap == "native" else 0.0, labels={"capability": cap})
    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS:
        pass


@contextlib.contextmanager
def _store(
    db: Any, owner: str, required: list[str], response: Response | None = None,
) -> Iterator[ChunkingTemplateStore]:
    """Enforce capability policy before work and report the backend that served it."""
    allowed = _fallback_allowed()
    store = ChunkingTemplateStore(db, owner, _FALLBACK_TEMPLATES if allowed else None)
    missing = [method for method in required if method in store.missing]
    if missing and not allowed:
        detail = {
            "success": False,
            "error": "Templates fallback store is disabled",
            "error_code": "FALLBACK_DISABLED",
            "details": [{"field": ",".join(missing), "message": "DB capability missing. Use a native media DB session.", "code": "DB_CAPABILITY"}],
            "hint": "Enable CHUNKING_TEMPLATES_FALLBACK_ENABLED=1 for dev/test or use a native media DB session in production.",
        }
        raise HTTPException(status_code=500, detail=detail)

    try:
        yield store
    finally:
        if response is not None:
            missing = missing or (sorted(store.missing) if store.used_fallback else [])
            _emit_db_capability_headers(response, db, missing)
            _set_db_capability_gauge(response)


def _not_found(name: str) -> HTTPException:
    return HTTPException(status_code=404, detail={
        "success": False, "error": f"Template '{name}' not found", "error_code": "NOT_FOUND",
    })


def _name_conflict(name: str) -> HTTPException:
    return HTTPException(status_code=409, detail={
        "success": False, "error": f"Template with name '{name}' already exists", "error_code": "CONFLICT",
    })


@router.get("", response_model=ChunkingTemplateListResponse)
async def list_templates(
    include_builtin: bool = Query(True, description="Include built-in templates"),
    include_custom: bool = Query(True, description="Include custom templates"),
    tags: Optional[list[str]] = Query(None, description="Filter by tags"),
    user_id: Optional[str] = Query(None, description="Filter by user ID"),
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user),
    response: _TemplateResponse = None,
) -> ChunkingTemplateListResponse:
    """
    List all available chunking templates with optional filtering.

    Returns:
        List of chunking templates matching the filter criteria
    """
    try:
        owner_user_id = _resolve_owner(user_id, current_user)
        with _store(db, owner_user_id, [LIST], response) as store:
            templates = store.list(include_builtin, include_custom, tags)
        if store.used_fallback:
            increment_counter("chunking_templates_fallback_list_total", labels={"mode": "fallback"})
        return ChunkingTemplateListResponse(
            templates=[ChunkingTemplateResponse.model_validate(row) for row in templates], total=len(templates),
        )

    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Error listing templates")
        raise HTTPException(status_code=500, detail="Failed to list chunking templates") from e


@router.get("/{template_name}", response_model=ChunkingTemplateResponse)
async def get_template(
    template_name: str,
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user),
    response: _TemplateResponse = None,
) -> ChunkingTemplateResponse:
    """
    Get a specific chunking template by name.

    Args:
        template_name: Name of the template to retrieve

    Returns:
        The requested chunking template

    Raises:
        404: Template not found
    """
    try:
        owner_user_id = _resolve_owner(None, current_user)
        with _store(db, owner_user_id, [GET], response) as store:
            template = store.get(template_name)
        if template is None:
            raise HTTPException(status_code=404, detail=f"Template '{template_name}' not found")
        return ChunkingTemplateResponse.model_validate(template)

    except HTTPException:
        raise
    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Error getting template")
        raise HTTPException(status_code=500, detail="Failed to get chunking template") from e


@router.post("", response_model=ChunkingTemplateResponse, status_code=201)
async def create_template(
    template_data: ChunkingTemplateCreate,
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user),
    response: _TemplateResponse = None,
) -> ChunkingTemplateResponse:
    """
    Create a new chunking template.

    Args:
        template_data: Template configuration and metadata

    Returns:
        The created chunking template

    Raises:
        400: Invalid template configuration
        409: Template with same name already exists
    """
    try:
        owner_user_id = _resolve_owner(template_data.user_id, current_user)
        with _store(db, owner_user_id, [CREATE, GET], response) as store:
            stored = store.create(
                template_data.name, json.dumps(model_dump_compat(template_data.template)),
                template_data.description, template_data.tags,
            )
        mode = "fallback" if store.used_fallback else "native"
        increment_counter("chunking_templates_create_total", labels={"mode": mode})
        return ChunkingTemplateResponse.model_validate(stored)
    except TemplateNameConflict as exc:
        raise _name_conflict(template_data.name) from exc
    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS as e:
        msg = str(e)
        if "Invalid template JSON" in msg:
            raise HTTPException(status_code=400, detail={"success": False, "error": msg, "error_code": "BAD_REQUEST"}) from e
        else:
            logger.error("Error creating template")
            raise HTTPException(
                status_code=500,
                detail={"success": False, "error": "Failed to create template", "error_code": "SERVER_ERROR"},
            ) from e


@router.put("/{template_name}", response_model=ChunkingTemplateResponse)
async def update_template(
    template_name: str,
    template_update: ChunkingTemplateUpdate,
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user),
    response: _TemplateResponse = None,
) -> ChunkingTemplateResponse:
    """
    Update an existing chunking template.

    Args:
        template_name: Name of the template to update
        template_update: Fields to update

    Returns:
        The updated chunking template

    Raises:
        400: Cannot modify built-in templates
        404: Template not found
    """
    try:
        owner_user_id = _resolve_owner(None, current_user)
        fields: dict[str, Any] = {}
        if template_update.template is not None:
            fields["template_json"] = json.dumps(model_dump_compat(template_update.template))
        if template_update.description is not None:
            fields["description"] = template_update.description
        if template_update.tags is not None:
            fields["tags"] = template_update.tags
        with _store(db, owner_user_id, [GET, UPDATE], response) as store:
            updated = store.update(template_name, fields)
        if updated is None:
            raise _not_found(template_name)
        with contextlib.suppress(_CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS):
            increment_counter("chunking_templates_update_total", labels={
                "mode": "fallback" if store.used_fallback else "native", "success": "true",
            })
        return ChunkingTemplateResponse.model_validate(updated)
    except BuiltinTemplate as exc:
        raise HTTPException(status_code=400, detail={
            "success": False, "error": "Cannot modify built-in templates", "error_code": "BUILTIN",
        }) from exc
    except InputError as exc:
        raise HTTPException(status_code=400, detail={
            "success": False, "error": "Invalid template update", "error_code": "BAD_REQUEST",
        }) from exc
    except HTTPException:
        raise
    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Error updating template")
        raise HTTPException(status_code=500, detail={"success": False, "error": "Failed to update template", "error_code": "SERVER_ERROR"}) from e


@router.delete("/{template_name}", status_code=204)
async def delete_template(
    template_name: str,
    hard_delete: bool = Query(False, description="Permanently delete template"),
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user),
    response: _TemplateResponse = None,
) -> None:
    """
    Delete a chunking template.

    Args:
        template_name: Name of the template to delete
        hard_delete: If true, permanently delete; otherwise soft delete

    Raises:
        400: Cannot delete built-in templates
        404: Template not found
    """
    try:
        owner_user_id = _resolve_owner(None, current_user)
        with _store(db, owner_user_id, [GET, DELETE], response) as store:
            if not store.delete(template_name, hard_delete):
                raise _not_found(template_name)
        with contextlib.suppress(_CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS):
            increment_counter("chunking_templates_delete_total", labels={
                "mode": "fallback" if store.used_fallback else "native",
                "hard": str(bool(hard_delete)).lower(), "success": "true",
            })
    except BuiltinTemplate as exc:
        raise HTTPException(status_code=400, detail={
            "success": False, "error": "Cannot delete built-in templates", "error_code": "BUILTIN",
        }) from exc
    except HTTPException:
        raise
    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Error deleting template")
        raise HTTPException(status_code=500, detail={"success": False, "error": "Failed to delete template", "error_code": "SERVER_ERROR"}) from e


@router.post("/apply", response_model=ApplyTemplateResponse)
async def apply_template(
    request: ApplyTemplateRequest,
    include_metadata: bool = Query(False, description="Return chunk metadata; if false, return only text list"),
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user),
    response: _TemplateResponse = None,
    http_request: Request = None,
) -> ApplyTemplateResponse:
    """
    Apply a chunking template to text.

    Args:
        request: Template name and text to chunk

    Returns:
        The chunked text results

    Raises:
        404: Template not found
        400: Template application error
    """
    try:
        owner_user_id = _resolve_owner(None, current_user)
        try:
            with _store(db, owner_user_id, [GET], response) as store:
                template_data = store.get(request.template_name)
        except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS as exc:
            logger.error("Failed to load chunking template for application")
            raise HTTPException(status_code=500, detail="Failed to get chunking template") from exc
        if template_data is None:
            raise _not_found(request.template_name)

        template, options = chunking_execution.prepare_saved_template(template_data, request.override_options or {})
        chunks = await chunking_execution.execute_saved_template(request.text, template, options, http_request, current_user)
        # Format according to include_metadata
        if include_metadata:
            out_chunks = chunks  # already List[Dict]
        else:
            out_chunks = [c.get("text", "") if isinstance(c, dict) else str(c) for c in chunks]

        increment_counter("chunking_templates_apply_total", labels={"template": template_data["name"]})
        return ApplyTemplateResponse(
            template_name=request.template_name,
            chunks=out_chunks,  # type: ignore[arg-type]
            metadata={
                "chunk_count": len(chunks),
                "template_version": template_data["version"],
                "applied_options": {
                    key: options[key]
                    for key in (
                        "method",
                        "max_size",
                        "overlap",
                        "language",
                        "tokenizer_name_or_path",
                        "hierarchical",
                        "min_chunk_size",
                        "preserve_sentences",
                        "code_mode",
                        "semantic_similarity_threshold",
                        "semantic_overlap_sentences",
                        "json_chunkable_data_key",
                        "summarization_detail",
                        "custom_chapter_pattern",
                        "proposition_engine",
                        "proposition_aggressiveness",
                        "proposition_min_proposition_length",
                        "proposition_prompt_profile",
                    )
                    if key in options
                },
            },
        )

    except HTTPException:
        raise
    except (ChunkingError, ValidationError) as exc:
        logger.error("Invalid chunking template application")
        raise HTTPException(status_code=400, detail="Invalid chunking template or options.") from exc
    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Error applying template")
        raise HTTPException(status_code=400, detail={"success": False, "error": f"Template application error: {str(e)}", "error_code": "BAD_REQUEST"}) from e


@router.post("/validate", response_model=TemplateValidationResponse)
async def validate_template(
    template_config: dict[str, Any] = Body(..., description="Template configuration to validate"),
    current_user: User = Depends(get_request_user),
) -> TemplateValidationResponse:
    """
    Validate a template configuration without saving it.

    Args:
        template_config: Template configuration to validate

    Returns:
        Validation results with any errors or warnings
    """
    try:
        parsed = TemplateConfig.model_validate(template_config)
        return TemplateValidationResponse(valid=True, errors=None, warnings=parsed.warnings() or None)
    except ValidationError as exc:
        errors = []
        for error in exc.errors():
            field = "".join(
                f"[{part}]" if isinstance(part, int) else f".{part}" for part in error["loc"]
            ).lstrip(".")
            errors.append(TemplateValidationError(field=field or "template_config", message=error["msg"]))
        return TemplateValidationResponse(valid=False, errors=errors, warnings=None)
    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Error validating template")
        return TemplateValidationResponse(
            valid=False,
            warnings=None,
            errors=[TemplateValidationError(
                field='template_config',
                message=f'Validation error: {str(e)}'
            )]
        )


@router.post("/match")
async def match_templates(
    media_type: Optional[str] = Query(None),
    title: Optional[str] = Query(None),
    url: Optional[str] = Query(None),
    filename: Optional[str] = Query(None),
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user),
    response: _TemplateResponse = None,
):
    """Return templates ranked by a simple metadata-based score for auto-apply."""
    try:
        owner_user_id = _resolve_owner(None, current_user)
        with _store(db, owner_user_id, [LIST], response) as store:
            templates = store.list(True, True, None)
        ranked = []
        for t in templates:
            try:
                cfg = json.loads(t['template_json']) if isinstance(t.get('template_json'), str) else (t.get('template_json') or {})
            except (TypeError, ValueError, json.JSONDecodeError):
                cfg = {}
            score, priority = TemplateClassifier.rank(cfg, media_type=media_type, title=title, url=url, filename=filename)
            if score > 0:
                ranked.append({"name": t['name'], "score": score, "priority": priority})
        # sort by score desc then priority desc
        ranked.sort(key=lambda x: (x['score'], x.get('priority', 0)), reverse=True)
        return {"matches": ranked}
    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS as e:
        raise HTTPException(status_code=500, detail="Failed to match chunking templates") from e


class LearnTemplateRequest(BaseModel):
    name: str
    example_text: Optional[str] = None
    description: Optional[str] = None
    save: bool = False
    classifier: Optional[dict[str, Any]] = None

    def build_template(self) -> dict[str, Any]:
        """Generate the preview and validate the complete configuration before a requested save."""
        boundaries = TemplateLearner.learn_boundaries(self.example_text or "")
        tmpl = {
            "name": self.name,
            "description": self.description or "Learned template",
            "chunking": {
                "method": "sentences",
                "config": {
                    "hierarchical": True,
                    "hierarchical_template": boundaries,
                    "classifier": self.classifier or {},
                }
            }
        }
        if self.save:
            try:
                validated = TemplateConfig.model_validate(tmpl)
            except ValidationError as exc:
                errors = [{**error, "loc": ("body", *error["loc"])} for error in exc.errors(include_context=False)]
                raise RequestValidationError(errors) from exc
            tmpl.update(validated.model_dump(exclude_unset=True))
        return tmpl


@router.post("/learn")
async def learn_template(
    req: LearnTemplateRequest,
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user),
    response: _TemplateResponse = None,
):
    """Learn a basic hierarchical boundary template from an example text and optionally save it."""
    try:
        owner_user_id = _resolve_owner(None, current_user)
        tmpl = await run_in_threadpool(req.build_template)
        if req.save:
            with _store(db, owner_user_id, [CREATE, GET], response) as store:
                store.create(req.name, json.dumps(tmpl), req.description or "Learned", ["learned"])
        return {"template": tmpl, "saved": req.save}
    except TemplateNameConflict as exc:
        raise _name_conflict(req.name) from exc
    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS as e:
        raise HTTPException(status_code=500, detail="Failed to learn chunking template") from e
