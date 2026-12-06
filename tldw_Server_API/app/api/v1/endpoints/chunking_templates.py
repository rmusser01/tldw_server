# chunking_templates.py
"""
API endpoints for managing chunking templates.
"""

import contextlib
import json
import os
from collections.abc import Iterator
from typing import Any, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Response
from loguru import logger
from pydantic import BaseModel

import tldw_Server_API.app.core.Chunking.templates as _templates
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
from tldw_Server_API.app.core.Chunking.chunker import Chunker
from tldw_Server_API.app.core.Chunking.regex_safety import check_pattern as _rx_check
from tldw_Server_API.app.core.Chunking.regex_safety import compile_flags as _rx_flags
from tldw_Server_API.app.core.Chunking.regex_safety import warn_ambiguity as _rx_warn
from tldw_Server_API.app.core.Chunking.templates import (
    ChunkingTemplate,
    TemplateClassifier,
    TemplateLearner,
    TemplateStage,
)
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
    response: Response = None,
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
    response: Response = None,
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
    response: Response = None,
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
    response: Response = None,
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
    response: Response = None,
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
    response: Response = None,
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
    response: Response = None,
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

        # Parse template JSON
        template_config = json.loads(template_data['template_json'])

        # Create ChunkingTemplate object
        stages = []

        # Add preprocessing stage if exists
        if 'preprocessing' in template_config:
            stages.append(TemplateStage(
                name='preprocess',
                operations=template_config['preprocessing'],
                enabled=True
            ))

        # Add chunking stage
        stages.append(TemplateStage(
            name='chunk',
            operations=[template_config['chunking']],
            enabled=True
        ))

        # Add postprocessing stage if exists
        if 'postprocessing' in template_config:
            stages.append(TemplateStage(
                name='postprocess',
                operations=template_config['postprocessing'],
                enabled=True
            ))

        template = ChunkingTemplate(
            name=template_data['name'],
            description=template_data['description'] or "",
            base_method=template_config['chunking']['method'],
            stages=stages,
            default_options=template_config['chunking'].get('config', {}),
            metadata={'tags': template_data['tags']}
        )

        # Apply template using TemplateProcessor
        processor = _templates.TemplateProcessor()

        # Override options if provided
        options = {}
        if request.override_options:
            options.update(request.override_options)

        chunks = processor.process_template(
            text=request.text,
            template=template,
            **options
        )
        # Format according to include_metadata
        if include_metadata:
            out_chunks = chunks  # already List[Dict]
        else:
            out_chunks = [c.get('text', '') if isinstance(c, dict) else str(c) for c in chunks]

        increment_counter("chunking_templates_apply_total", labels={"template": template_data['name']})
        return ApplyTemplateResponse(
            template_name=request.template_name,
            chunks=out_chunks,  # type: ignore[arg-type]
            metadata={
                'chunk_count': len(chunks),
                'template_version': template_data['version']
            }
        )

    except HTTPException:
        raise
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
    errors = []
    warnings = []

    try:
        # First pass: try structured validation using TemplateConfig.
        # Do not expose 422; convert validation errors into a 200 response payload.
        from pydantic import ValidationError
        try:
            parsed = TemplateConfig.model_validate(template_config)  # type: ignore[arg-type]
            # Use normalized dict for the remaining checks
            template_config = model_dump_compat(parsed)  # type: ignore[assignment]
        except ValidationError as ve:
            for err in ve.errors():
                loc = err.get('loc') or []
                field = '.'.join(str(x) for x in loc) if isinstance(loc, (list, tuple)) else str(loc)
                msg = err.get('msg') or 'Invalid value'
                errors.append(TemplateValidationError(field=field or 'template_config', message=str(msg)))
            return TemplateValidationResponse(valid=False, errors=errors, warnings=warnings or None)

        # Check required fields
        if 'chunking' not in template_config:
            errors.append(TemplateValidationError(
                field='chunking',
                message='Chunking configuration is required'
            ))
        else:
            chunking = template_config['chunking']
            if 'method' not in chunking:
                errors.append(TemplateValidationError(
                    field='chunking.method',
                    message='Chunking method is required'
                ))
            else:
                # Validate chunking method against actual available methods
                try:
                    available_methods = Chunker().get_available_methods()
                except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS:
                    available_methods = ['words', 'sentences', 'paragraphs', 'tokens', 'semantic', 'json', 'xml', 'ebook_chapters', 'rolling_summarize', 'structure_aware', 'propositions']
                if chunking['method'] not in available_methods:
                    errors.append(TemplateValidationError(
                        field='chunking.method',
                        message=f"Unknown chunking method '{chunking['method']}'. Valid methods: {', '.join(sorted(available_methods))}"
                    ))

        # Validate hierarchical options (either top-level or inside chunking.config)
        def _get_cfg_path(cfg: dict[str, Any], path: list[str]) -> Optional[Any]:
            cur = cfg
            for key in path:
                if not isinstance(cur, dict) or key not in cur:
                    return None
                cur = cur[key]
            return cur

        hier_flag = _get_cfg_path(template_config, ['chunking', 'config', 'hierarchical'])
        hier_tpl = _get_cfg_path(template_config, ['chunking', 'config', 'hierarchical_template'])
        if hier_flag is not None and not isinstance(hier_flag, bool):
            errors.append(TemplateValidationError(
                field='chunking.config.hierarchical',
                message='hierarchical must be a boolean'
            ))
        # Validate boundaries with limits
        if isinstance(hier_tpl, dict) and 'boundaries' in hier_tpl:
            boundaries = hier_tpl.get('boundaries')
            if not isinstance(boundaries, list):
                errors.append(TemplateValidationError(
                    field='chunking.config.hierarchical_template.boundaries',
                    message='boundaries must be a list'
                ))
            else:
                if len(boundaries) > 20:
                    errors.append(TemplateValidationError(
                        field='chunking.config.hierarchical_template.boundaries',
                        message='Too many boundary rules (max 20)'
                    ))
                for i, rule in enumerate(boundaries[:20]):
                    if not isinstance(rule, dict) or 'pattern' not in rule:
                        errors.append(TemplateValidationError(
                            field=f'chunking.config.hierarchical_template.boundaries[{i}]',
                            message='Each boundary must include a pattern'
                        ))
                        continue
                    pat = str(rule.get('pattern') or '')
                    # Safety check (length + nested quantifier guard + compile test)
                    err = _rx_check(pat, max_len=256)
                    if err:
                        with contextlib.suppress(_CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS):
                            increment_counter("chunking_templates_regex_reject_total", labels={"reason": "safety_check"})
                        errors.append(TemplateValidationError(
                            field=f'chunking.config.hierarchical_template.boundaries[{i}].pattern',
                            message=err
                        ))
                    flags_str = str(rule.get('flags') or '').lower()
                    re_flags, ferr = _rx_flags(flags_str)
                    if ferr:
                        with contextlib.suppress(_CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS):
                            increment_counter("chunking_templates_regex_reject_total", labels={"reason": "flags"})
                        errors.append(TemplateValidationError(
                            field=f'chunking.config.hierarchical_template.boundaries[{i}].flags',
                            message=ferr
                        ))
                    # Ambiguity warning (non-fatal)
                    w = _rx_warn(pat)
                    if w:
                        warnings.append(TemplateValidationError(
                            field=f'chunking.config.hierarchical_template.boundaries[{i}].pattern',
                            message=w
                        ))

        # Validate classifier
        classifier = template_config.get('classifier') or _get_cfg_path(template_config, ['chunking', 'config', 'classifier'])
        if classifier is not None and not isinstance(classifier, dict):
            errors.append(TemplateValidationError(
                field='classifier',
                message='classifier must be an object'
            ))
        elif isinstance(classifier, dict):
            ms = classifier.get('min_score')
            if ms is not None:
                try:
                    f = float(ms)
                    if f < 0 or f > 1:
                        raise ValueError
                except (TypeError, ValueError):
                    errors.append(TemplateValidationError(field='classifier.min_score', message='min_score must be in [0,1]'))
            pr = classifier.get('priority')
            if pr is not None and not isinstance(pr, int):
                errors.append(TemplateValidationError(field='classifier.priority', message='priority must be integer'))
            # Validate classifier regex patterns with light guardrails
            for key in ('filename_regex', 'title_regex', 'url_regex'):
                pat = classifier.get(key)
                if pat is None:
                    continue
                if not isinstance(pat, str):
                    errors.append(TemplateValidationError(field=f'classifier.{key}', message='must be a string'))
                    continue
                if len(pat) > 128:
                    errors.append(TemplateValidationError(field=f'classifier.{key}', message='Pattern too long (max 128)'))
                    continue
                perr = _rx_check(pat, max_len=128)
                if perr:
                    with contextlib.suppress(_CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS):
                        increment_counter("chunking_templates_regex_reject_total", labels={"reason": "classifier"})
                    errors.append(TemplateValidationError(field=f'classifier.{key}', message=perr))

        # Validate preprocessing operations
        if 'preprocessing' in template_config:
            if not isinstance(template_config['preprocessing'], list):
                errors.append(TemplateValidationError(
                    field='preprocessing',
                    message='Preprocessing must be a list of operations'
                ))
            else:
                for i, op in enumerate(template_config['preprocessing']):
                    if not isinstance(op, dict) or 'operation' not in op:
                        errors.append(TemplateValidationError(
                            field=f'preprocessing[{i}]',
                            message='Each preprocessing operation must have an "operation" field'
                        ))

        # Validate postprocessing operations
        if 'postprocessing' in template_config:
            if not isinstance(template_config['postprocessing'], list):
                errors.append(TemplateValidationError(
                    field='postprocessing',
                    message='Postprocessing must be a list of operations'
                ))
            else:
                for i, op in enumerate(template_config['postprocessing']):
                    if not isinstance(op, dict) or 'operation' not in op:
                        errors.append(TemplateValidationError(
                            field=f'postprocessing[{i}]',
                            message='Each postprocessing operation must have an "operation" field'
                        ))

        # Try to serialize as JSON to catch any serialization issues
        try:
            json.dumps(template_config)
        except (TypeError, ValueError) as e:
            errors.append(TemplateValidationError(
                field='template_config',
                message=f'Template configuration is not JSON serializable: {str(e)}'
            ))

        return TemplateValidationResponse(
            valid=len(errors) == 0,
            errors=errors if errors else None,
            warnings=warnings if warnings else None
        )

    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Error validating template")
        return TemplateValidationResponse(
            valid=False,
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
    response: Response = None,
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
            s = TemplateClassifier.score(cfg, media_type=media_type, title=title, url=url, filename=filename)
            if s > 0:
                ranked.append({"name": t['name'], "score": s, "priority": (cfg.get('classifier') or {}).get('priority', 0)})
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


@router.post("/learn")
async def learn_template(
    req: LearnTemplateRequest,
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user),
    response: Response = None,
):
    """Learn a basic hierarchical boundary template from an example text and optionally save it."""
    try:
        owner_user_id = _resolve_owner(None, current_user)
        boundaries = TemplateLearner.learn_boundaries(req.example_text or "")
        tmpl = {
            "name": req.name,
            "description": req.description or "Learned template",
            "chunking": {
                "method": "sentences",
                "config": {
                    "hierarchical": True,
                    "hierarchical_template": boundaries,
                    "classifier": req.classifier or {},
                }
            }
        }
        if req.save:
            with _store(db, owner_user_id, [CREATE, GET], response) as store:
                store.create(req.name, json.dumps(tmpl), req.description or "Learned", ["learned"])
        return {"template": tmpl, "saved": req.save}
    except TemplateNameConflict as exc:
        raise _name_conflict(req.name) from exc
    except _CHUNKING_TEMPLATES_NONCRITICAL_EXCEPTIONS as e:
        raise HTTPException(status_code=500, detail="Failed to learn chunking template") from e
