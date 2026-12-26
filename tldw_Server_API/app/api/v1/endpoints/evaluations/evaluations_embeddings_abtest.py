"""
Embeddings A/B test endpoints extracted from evaluations_unified.
"""

import contextlib
import json
import os
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response
from fastapi.encoders import jsonable_encoder
from loguru import logger
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal, TokenScopeGuard, User

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_auth import (
    check_evaluation_rate_limit,
    enforce_heavy_evaluations_admin,
    get_evaluation_identity,
    get_eval_request_user,
    verify_api_key,
)
from tldw_Server_API.app.api.v1.utils.pagination import build_page_pagination_meta
from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import (
    ArmSummary,
    EmbeddingsABTestCreateRequest,
    EmbeddingsABTestCreateResponse,
    EmbeddingsABTestResultRow,
    EmbeddingsABTestResultsResponse,
    EmbeddingsABTestResultSummary,
    EmbeddingsABTestRunRequest,
    EmbeddingsABTestStatusResponse,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.embeddings_abtest_schemas import ABTestDefinitionConflict
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_jobs import (
    ABTEST_JOBS_DOMAIN,
    ABTEST_JOBS_JOB_TYPE,
    abtest_jobs_idempotency_key,
    abtest_jobs_queue,
)
from tldw_Server_API.app.core.DB_Management.embeddings_abtest_schemas import SignificanceMetric
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_service import (
    EmbeddingsABTestPolicyError,
    compute_significance,
)
from tldw_Server_API.app.core.Evaluations.run_state import normalize_run_status
from tldw_Server_API.app.core.testing import env_flag_enabled
import tldw_Server_API.app.core.Evaluations.audit_adapter as _audit_adapter
import tldw_Server_API.app.core.Evaluations.embeddings_abtest_jobs as _embeddings_abtest_jobs
import tldw_Server_API.app.core.Evaluations.embeddings_abtest_service as _embeddings_abtest_service
import tldw_Server_API.app.core.Evaluations.unified_evaluation_service as _unified_evaluation_service

abtest_router = APIRouter()

_EMB_ABTEST_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    json.JSONDecodeError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)


def _parse_abtest_stats(row: dict[str, object] | None) -> dict[str, Any]:
    if not row:
        return {}
    raw_stats = row.get("stats_json")
    if isinstance(raw_stats, dict):
        return raw_stats
    if raw_stats is None:
        return {}
    try:
        parsed = json.loads(str(raw_stats))
    except _EMB_ABTEST_NONCRITICAL_EXCEPTIONS:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _abtest_status_response(test_id: str, row: dict[str, object] | None) -> EmbeddingsABTestStatusResponse:
    stats = _parse_abtest_stats(row)
    progress = stats.get("progress")
    return EmbeddingsABTestStatusResponse(
        test_id=test_id,
        status=normalize_run_status(row.get("status") if row else None),
        progress=progress if isinstance(progress, dict) else None,
    )


async def _start_embeddings_abtest_run(
    *,
    test_id: str,
    cfg: Any,
    db: Any,
    identity: Any,
    media_db: Any,
    idempotency_key: Optional[str] = None,
) -> EmbeddingsABTestStatusResponse:
    # In testing mode, execute synchronously to make polling deterministic
    testing = False
    try:
        testing = env_flag_enabled("TESTING")
    except _EMB_ABTEST_NONCRITICAL_EXCEPTIONS:
        testing = False

    if testing:
        execution_id = f"sync:{idempotency_key or uuid.uuid4().hex}"
        score_run = _embeddings_abtest_service.abtest_result_prefix(execution_id)
        logger.info(f"A/B test running synchronously in TESTING mode: {test_id}")
        with contextlib.suppress(_EMB_ABTEST_NONCRITICAL_EXCEPTIONS):
            db.set_abtest_status(
                test_id,
                'running',
                stats_json={"progress": {"phase": 0.01}},
                created_by=identity.created_by, score_run=score_run, admit_run=True,
            )
        await _audit_adapter.log_run_started_async(
            user_id=identity.user_scope,
            run_id=str(test_id),
            eval_id=test_id,
            target_model="embeddings_abtest",
        )
        run_error: Optional[Exception] = None
        try:
            await _embeddings_abtest_service.run_abtest_full(
                db, cfg, test_id, identity.user_scope, media_db, execution_id=execution_id,
            )
        except _EMB_ABTEST_NONCRITICAL_EXCEPTIONS as _e:
            run_error = _e
            with contextlib.suppress(_EMB_ABTEST_NONCRITICAL_EXCEPTIONS):
                logger.warning("A/B test synchronous run failed")
        try:
            if idempotency_key:
                db.record_idempotency("emb_abtest_run", idempotency_key, test_id, identity.created_by)
        except _EMB_ABTEST_NONCRITICAL_EXCEPTIONS:
            pass
        if run_error is not None:
            with contextlib.suppress(_EMB_ABTEST_NONCRITICAL_EXCEPTIONS):
                db.set_abtest_status(
                    test_id,
                    'failed',
                    stats_json={"error": str(run_error)},
                    created_by=identity.created_by, score_run=score_run,
                )
            return EmbeddingsABTestStatusResponse(test_id=test_id, status='failed', progress={"phase": 0.0})
        return EmbeddingsABTestStatusResponse(test_id=test_id, status='completed', progress={"phase": 1.0})

    try:
        jm = _embeddings_abtest_jobs.abtest_jobs_manager()
        job_payload = {
            "test_id": test_id,
            "config": cfg.model_dump(),
            "user_id": identity.user_scope,
        }
        job_row = jm.create_job(
            domain=ABTEST_JOBS_DOMAIN,
            queue=abtest_jobs_queue(),
            job_type=ABTEST_JOBS_JOB_TYPE,
            payload=job_payload,
            owner_user_id=identity.user_scope,
            priority=5,
            max_retries=3,
            idempotency_key=abtest_jobs_idempotency_key(test_id, idempotency_key),
        )
        job_ref = job_row.get("uuid") or job_row.get("id")
        with contextlib.suppress(_EMB_ABTEST_NONCRITICAL_EXCEPTIONS):
            db.set_abtest_status(
                test_id,
                'running',
                stats_json={"progress": {"phase": 0.01}, "job_id": job_ref},
                created_by=identity.created_by,
                admit_run=True,
                score_run=(
                    _embeddings_abtest_service.abtest_result_prefix(f"job:{job_ref}") if job_ref is not None else None
                ),
            )
        await _audit_adapter.log_run_started_async(
            user_id=identity.user_scope,
            run_id=str(job_ref or test_id),
            eval_id=test_id,
            target_model="embeddings_abtest",
        )
    except _EMB_ABTEST_NONCRITICAL_EXCEPTIONS as exc:
        logger.error("Failed to enqueue A/B test job")
        raise HTTPException(status_code=500, detail="Failed to enqueue A/B test job") from exc

    logger.info(f"A/B test enqueued via Jobs: {test_id}")
    try:
        if idempotency_key:
            db.record_idempotency("emb_abtest_run", idempotency_key, test_id, identity.created_by)
    except _EMB_ABTEST_NONCRITICAL_EXCEPTIONS:
        pass
    return EmbeddingsABTestStatusResponse(test_id=test_id, status='running', progress={"phase": 0.05})


@abtest_router.post(
    "/embeddings/abtest",
    response_model=EmbeddingsABTestCreateResponse,
    dependencies=[Depends(TokenScopeGuard("workflows", require_if_present=True, endpoint_id="evals.embeddings_abtest.create"))],
)
async def create_embeddings_abtest(
    payload: EmbeddingsABTestCreateRequest,
    user_ctx: str = Depends(verify_api_key),
    _: None = Depends(check_evaluation_rate_limit),
    current_user: User = Depends(get_eval_request_user),  # noqa: B008 -- FastAPI dependency injection default
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    response: Response = None,
    media_db: Any = Depends(get_media_db_for_user),
    principal: Optional[AuthPrincipal] = Depends(get_auth_principal),  # noqa: B008 -- FastAPI dependency injection default
):
    identity = get_evaluation_identity(current_user)
    svc = _unified_evaluation_service.get_unified_evaluation_service_for_user(identity.user_scope)
    db = svc.db
    try:
        test_id, replay = db.create_or_get_abtest(
            name=payload.name, config=payload.config, created_by=identity.created_by, idempotency_key=idempotency_key,
            validate_new=lambda cfg: _embeddings_abtest_service.validate_abtest_policy(cfg, user=current_user),
        )
    except EmbeddingsABTestPolicyError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except ABTestDefinitionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if replay:
        if response is not None and idempotency_key:
            response.headers["X-Idempotent-Replay"] = "true"
            response.headers["Idempotency-Key"] = idempotency_key
        return EmbeddingsABTestCreateResponse(test_id=test_id, status="created")
    logger.info(f"A/B test created: {test_id} by {identity.created_by}")
    await _audit_adapter.log_evaluation_created_async(
        user_id=identity.user_scope,
        eval_id=test_id,
        name=payload.name,
        eval_type="embeddings_abtest",
    )
    if payload.run_immediately:
        resolved_principal = principal if isinstance(principal, AuthPrincipal) else None
        enforce_heavy_evaluations_admin(resolved_principal)
        run_status = await _start_embeddings_abtest_run(
            test_id=test_id,
            cfg=payload.config,
            db=db,
            identity=identity,
            media_db=None if getattr(media_db, "dependency", None) is not None else media_db,
            idempotency_key=f"{idempotency_key}:run" if idempotency_key else None,
        )
        return EmbeddingsABTestCreateResponse(test_id=test_id, status=run_status.status)
    return EmbeddingsABTestCreateResponse(test_id=test_id, status='created')


@abtest_router.post(
    "/embeddings/abtest/{test_id}/run",
    response_model=EmbeddingsABTestStatusResponse,
)
async def run_embeddings_abtest(
    test_id: str,
    payload: EmbeddingsABTestRunRequest,
    user_ctx: str = Depends(verify_api_key),
    _: None = Depends(check_evaluation_rate_limit),
    __: None = Depends(TokenScopeGuard("workflows", require_if_present=True, require_schedule_match=False, allow_admin_bypass=True, endpoint_id="evals.embeddings_abtest.run", count_as="run")),
    media_db = Depends(get_media_db_for_user),
    principal: AuthPrincipal = Depends(get_auth_principal),  # noqa: B008 -- FastAPI dependency injection default
    current_user: User = Depends(get_eval_request_user),  # noqa: B008 -- FastAPI dependency injection default
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    response: Response = None,
):
    enforce_heavy_evaluations_admin(principal)
    identity = get_evaluation_identity(current_user)
    svc = _unified_evaluation_service.get_unified_evaluation_service_for_user(identity.user_scope)
    db = svc.db
    row = db.get_abtest(test_id, created_by=identity.created_by)
    if not row:
        raise HTTPException(status_code=404, detail="abtest not found")
    try:
        cfg = db.resolve_abtest_run_config(row, payload.config)
    except ABTestDefinitionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if idempotency_key:
        try:
            prior = db.lookup_idempotency("emb_abtest_run", idempotency_key, identity.created_by)
            if prior and prior != test_id:
                raise HTTPException(status_code=409, detail="Run key already belongs to another A/B definition")
            if prior:
                logger.info(f"A/B test run idempotent hit: {test_id}")
                if response is not None:
                    try:
                        response.headers["X-Idempotent-Replay"] = "true"
                        response.headers["Idempotency-Key"] = idempotency_key
                    except _EMB_ABTEST_NONCRITICAL_EXCEPTIONS:
                        pass
                return _abtest_status_response(test_id, row)
        except _EMB_ABTEST_NONCRITICAL_EXCEPTIONS:
            pass
    try:
        _embeddings_abtest_service.validate_abtest_policy(cfg, user=current_user)
    except EmbeddingsABTestPolicyError as exc:
        with contextlib.suppress(_EMB_ABTEST_NONCRITICAL_EXCEPTIONS):
            db.set_abtest_status(
                test_id,
                'failed',
                stats_json={"error": str(exc), "policy": exc.details, "status_code": exc.status_code},
                created_by=identity.created_by,
            )
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    return await _start_embeddings_abtest_run(
        test_id=test_id,
        cfg=cfg,
        db=db,
        identity=identity,
        media_db=media_db,
        idempotency_key=idempotency_key,
    )


@abtest_router.get("/embeddings/abtest/{test_id}", response_model=EmbeddingsABTestResultSummary)
async def get_embeddings_abtest_status(
    test_id: str,
    user_ctx: str = Depends(verify_api_key),
    _: None = Depends(check_evaluation_rate_limit),
    current_user: User = Depends(get_eval_request_user),  # noqa: B008
):
    identity = get_evaluation_identity(current_user)
    svc = _unified_evaluation_service.get_unified_evaluation_service_for_user(identity.user_scope)
    row = svc.db.get_abtest(test_id, created_by=identity.created_by)
    if not row:
        raise HTTPException(status_code=404, detail="abtest not found")
    status_val = normalize_run_status(row.get('status'))
    aggregates = _parse_abtest_stats(row).get("aggregates")
    if not isinstance(aggregates, dict):
        aggregates = {}
    arms_rows = svc.db.get_abtest_arms(test_id, created_by=identity.created_by)
    arms = []
    for ar in arms_rows:
        metrics = aggregates.get(ar['arm_id']) or {}
        doc_counts = {}
        try:
            arm_stats = _parse_abtest_stats(ar)
            if "doc_count" in arm_stats:
                doc_counts["docs"] = int(arm_stats.get("doc_count") or 0)
            if "chunk_count" in arm_stats:
                doc_counts["chunks"] = int(arm_stats.get("chunk_count") or 0)
        except _EMB_ABTEST_NONCRITICAL_EXCEPTIONS:
            doc_counts = {}
        arms.append(ArmSummary(
            arm_id=ar['arm_id'],
            provider=ar['provider'],
            model=ar['model_id'],
            dimensions=ar.get('dimensions'),
            metrics=metrics,
            latency_ms={
                "p50": metrics.get('latency_ms_p50', 0.0),
                "p95": metrics.get('latency_ms_p95', 0.0),
                "mean": metrics.get('latency_ms_mean', 0.0),
            },
            doc_counts=doc_counts
        ))
    return EmbeddingsABTestResultSummary(test_id=test_id, status=status_val, arms=arms)


@abtest_router.get("/embeddings/abtest/{test_id}/results", response_model=EmbeddingsABTestResultsResponse)
async def get_embeddings_abtest_results(
    test_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
    user_ctx: str = Depends(verify_api_key),
    _: None = Depends(check_evaluation_rate_limit),
    current_user: User = Depends(get_eval_request_user),  # noqa: B008
):
    def _parse_json(value, default):
        if value is None:
            return default
        if isinstance(value, (list, dict)):
            return value
        try:
            parsed = json.loads(value)
        except _EMB_ABTEST_NONCRITICAL_EXCEPTIONS:
            return default
        return parsed if isinstance(parsed, (list, dict)) else default

    def _parse_float_list(value):
        parsed = _parse_json(value, None)
        if not isinstance(parsed, list):
            return None
        out = []
        for item in parsed:
            try:
                out.append(float(item))
            except (TypeError, ValueError):
                continue
        return out

    identity = get_evaluation_identity(current_user)
    svc = _unified_evaluation_service.get_unified_evaluation_service_for_user(identity.user_scope)
    rows, total = svc.db.list_abtest_results(
        test_id,
        limit=page_size,
        offset=(page-1)*page_size,
        created_by=identity.created_by,
    )
    row = svc.db.get_abtest(test_id, created_by=identity.created_by)
    if not row:
        raise HTTPException(status_code=404, detail="abtest not found")
    status_val = normalize_run_status(row.get('status'))
    aggregates = _parse_abtest_stats(row).get("aggregates")
    if not isinstance(aggregates, dict):
        aggregates = {}
    arms_rows = svc.db.get_abtest_arms(test_id, created_by=identity.created_by)
    arms = []
    for ar in arms_rows:
        metrics = aggregates.get(ar['arm_id']) or {}
        arms.append(ArmSummary(
            arm_id=ar['arm_id'],
            provider=ar['provider'],
            model=ar['model_id'],
            dimensions=ar.get('dimensions'),
            metrics=metrics,
            latency_ms={
                "p50": metrics.get('latency_ms_p50', 0.0),
                "p95": metrics.get('latency_ms_p95', 0.0),
                "mean": metrics.get('latency_ms_mean', 0.0),
            },
            doc_counts={}
        ))
    summary = EmbeddingsABTestResultSummary(test_id=test_id, status=status_val, arms=arms)
    results = []
    for r in rows:
        ranked_ids = _parse_json(r.get("ranked_ids"), [])
        scores = _parse_json(r.get("scores"), None)
        metrics = _parse_json(r.get("metrics_json"), {})
        results.append(
            EmbeddingsABTestResultRow(
                result_id=str(r.get("result_id")),
                test_id=str(r.get("test_id") or test_id),
                arm_id=str(r.get("arm_id")),
                query_id=str(r.get("query_id")),
                ranked_ids=ranked_ids if isinstance(ranked_ids, list) else [],
                scores=scores if isinstance(scores, list) else None,
                metrics=metrics if isinstance(metrics, dict) else {},
                latency_ms=float(r.get("latency_ms")) if r.get("latency_ms") is not None else None,
                ranked_distances=_parse_float_list(r.get("ranked_distances")),
                ranked_metadatas=_parse_json(r.get("ranked_metadatas"), None),
                ranked_documents=_parse_json(r.get("ranked_documents"), None),
                rerank_scores=_parse_float_list(r.get("rerank_scores")),
                created_at=jsonable_encoder(r.get("created_at")),
            )
        )
    return EmbeddingsABTestResultsResponse(
        summary=summary,
        results=results,
        page=page,
        page_size=page_size,
        total=total,
        pagination=build_page_pagination_meta(
            page=page,
            per_page=page_size,
            total=total,
            total_pages=(total + page_size - 1) // page_size,
        ),
    )


@abtest_router.get("/embeddings/abtest/{test_id}/significance")
async def get_embeddings_abtest_significance(
    test_id: str,
    metric: SignificanceMetric = Query("ndcg"),
    user_ctx: str = Depends(verify_api_key),
    _: None = Depends(check_evaluation_rate_limit),
    current_user: User = Depends(get_eval_request_user),  # noqa: B008
):
    identity = get_evaluation_identity(current_user)
    svc = _unified_evaluation_service.get_unified_evaluation_service_for_user(identity.user_scope)
    abtest = svc.db.get_abtest(test_id, created_by=identity.created_by)
    if abtest is None:
        raise HTTPException(404, "abtest not found")
    return compute_significance(svc.db, test_id, metric=metric)
