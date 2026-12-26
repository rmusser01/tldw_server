"""
Prompt Studio Test Cases API

Owns the test corpus for a project. Test cases provide inputs,
expected outputs, and metadata (tags, golden flag) to enable
repeatable evaluation and optimization of prompts.

Key responsibilities
- CRUD for individual and bulk test cases
- Import/export test cases (CSV/JSON)
- Generate test cases from descriptions or signatures
- Filter/search/paginate lists by tags, golden status, signatures

Security
- Read operations require project access
- Write operations require project write access
- Rate limits applied to generation endpoints
"""

from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Path, Query, Request, UploadFile, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response
from loguru import logger

import tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps as _prompt_studio_deps
import tldw_Server_API.app.core.LLM_Calls.provider_metadata as _provider_metadata
import tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_generator as _test_case_generator
import tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_io as _test_case_io
import tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_manager as _test_case_manager
import tldw_Server_API.app.core.Provider_Credentials.byok_helpers as _byok_helpers
import tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime as _provider_credential_runtime
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import require_expected_user
from tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps import (
    PromptStudioDatabase,
    SecurityConfig,
    check_rate_limit,
    get_prompt_studio_db,
    get_prompt_studio_user,
    get_security_config,
    require_project_access,
)

# Local imports
from tldw_Server_API.app.api.v1.schemas.prompt_studio_base import (
    PageListResponse,
    StandardResponse,
)
from tldw_Server_API.app.api.v1.schemas.prompt_studio_test import (
    AblationRunDetail,
    ReviewedCaseResponse,
    ReviewedCaseSummary,
    RunTestCasesSimpleRequest,
    TestCaseBulkCreate,
    TestCaseCreate,
    TestCaseExportRequest,
    TestCaseGenerateRequest,
    TestCaseImportRequest,
    TestCaseResponse,
    TestCaseUpdate,
    TestRunHistoryResponse,
)
from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.api.v1.utils.pagination import build_page_pagination_meta
from tldw_Server_API.app.api.v1.utils.prompt_studio_resource_binding import (
    authoritative_prompt_project,
    require_test_cases_in_project,
)
from tldw_Server_API.app.core.Chat.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import ConflictError, DatabaseError, InputError
from tldw_Server_API.app.core.exceptions import raise_detached_error
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import (
    provider_auth_is_resolved,
)
from tldw_Server_API.app.core.LLM_Calls.provider_results import ADMIN_POLICY_CODES
from tldw_Server_API.app.core.Prompt_Management.structured_prompts import StructuredPromptAssemblyError
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
    capture_provider_override_call_snapshot,
)
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    configured_provider_model_from_snapshot,
    mark_provider_credential_used,
)
from tldw_Server_API.app.core.Utils.pydantic_compat import model_dump_compat

PROMPT_STUDIO_TEST_CASE_EXCEPTIONS = (
    DatabaseError,
    InputError,
    ConflictError,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
)


def _credential_http_exception(exc: ByokResolutionError) -> HTTPException:
    code = str(getattr(exc, "policy_code", None) or exc.code)
    return HTTPException(
        status_code=(
            status.HTTP_403_FORBIDDEN
            if code in ADMIN_POLICY_CODES | {"credential_scope_revoked"}
            else status.HTTP_503_SERVICE_UNAVAILABLE
        ),
        detail={
            "error_code": code,
            "message": "Provider credentials are unavailable.",
        },
    )

########################################################################################################################
# Router Setup

router = APIRouter(
    prefix="/api/v1/prompt-studio/test-cases",
    tags=["Prompt Studio"],
    responses={
        401: {"description": "Unauthorized"},
        403: {"description": "Forbidden"},
        404: {"description": "Not found"},
        429: {"description": "Rate limit exceeded"}
    }
)


@router.get("/runs", response_model=PageListResponse, dependencies=[Depends(require_expected_user)])
async def list_test_runs(
    project_id: int = Query(..., ge=1),
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    user_context: dict = Depends(get_prompt_studio_user),
) -> PageListResponse:
    """Read saved execution history after authorizing its actual project."""
    await _prompt_studio_deps.require_project_access(project_id, user_context=user_context, db=db)
    try:
        result = db.list_test_runs(project_id, page=page, per_page=per_page)
        pagination = result["pagination"]
        return PageListResponse(success=True,
            data=[TestRunHistoryResponse(**row) for row in result["test_runs"]], metadata=pagination,
            pagination=build_page_pagination_meta(**pagination))
    except DatabaseError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to read test run history") from exc


def _ablation_run_detail(db: PromptStudioDatabase, row: dict) -> AblationRunDetail:
    """Disclose a stored answer only when the owning experiment confirms its identity and grade."""
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation_evidence import verify_cell

    params = row["model_params"]
    try:
        binding = params["ablation"]
        owner = binding["optimization_uuid"]
        if not isinstance(owner, str) or not owner:
            raise ValueError
        oid = db.bootstrap.optimization_by_uuid(row["project_id"], owner)
        state = db.get_bootstrap_state(oid) if oid is not None else None
        if (
            not state
            or state.get("version") != 1
            or state["snapshot"]["protocol"] != "studio_ablation_v1"
            or state["snapshot"]["preview"]["digest"] != state["preview_digest"]
            or state["snapshot"]["sources"]["original"]["project_id"] != row["project_id"]
            or row["scores"]["protocol"] != "studio_ablation_v1"
        ):
            raise ValueError
        case_id, role = row["test_case_id"], binding["variant"]
        sides = state["sides"]
        cell = sides[str(case_id)][role]
        if cell["run_id"] != row["id"] or case_id not in state["snapshot"]["preview"]["held_out_ids"]:
            raise ValueError
        seen = {
            item["run_id"]
            for key, cells in sides.items()
            for variant, item in cells.items()
            if (key, variant) != (str(case_id), role) and item.get("run_id") is not None
        }
        verify_cell(db, state, case_id, role, cell, seen, run=row)
        output_state, limit = params["output_state"], params["output_limit"]
        if type(limit) is not int or limit <= 0:
            raise ValueError
        answer = (row.get("outputs") or {}).get("response")
        if not isinstance(answer, str) or not answer or len(answer) > limit or output_state == "unavailable":
            output_state = "unavailable"
            answer = None
        return AblationRunDetail(
            **{**row, "outputs": {"response": answer} if answer is not None else None},
            ablation=binding,
            output_state=output_state,
            output_limit=limit,
        )
    except (KeyError, ValueError, TypeError, AttributeError):
        raise HTTPException(status_code=404, detail="Test run not found") from None


@router.get("/runs/{run_id}", response_model=StandardResponse, dependencies=[Depends(require_expected_user)])
async def get_test_run(
    run_id: int = Path(..., ge=1),
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    user_context: dict = Depends(get_prompt_studio_user),
) -> StandardResponse:
    """Open one immutable snapshot; the caller cannot substitute its project."""
    try:
        row = db.get_test_run(run_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Test run not found")
        await _prompt_studio_deps.require_project_access(row["project_id"], user_context=user_context, db=db)
        params = row.get("model_params")
        scores = row.get("scores")
        if (isinstance(params, dict) and "ablation" in params) or (
            isinstance(scores, dict) and scores.get("protocol") == "studio_ablation_v1"
        ):
            return StandardResponse(success=True, data=_ablation_run_detail(db, row))
        return StandardResponse(success=True, data=TestRunHistoryResponse(**row))
    except DatabaseError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to read test run") from exc

########################################################################################################################
# Test Case CRUD Endpoints

# Compatibility: simple POST on base path returns test case object directly
@router.post("", status_code=status.HTTP_201_CREATED)
async def create_test_case_simple(
    test_case_data: TestCaseCreate,
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    security_config: SecurityConfig = Depends(get_security_config),
    user_context: dict = Depends(get_prompt_studio_user)
) -> dict[str, Any]:
    resp = await create_test_case(test_case_data, db, security_config, user_context)  # type: ignore[arg-type]
    # Unwrap StandardResponse regardless of Pydantic/dict
    obj = resp.model_dump() if hasattr(resp, "model_dump") else resp if isinstance(resp, dict) else {}
    data = obj.get("data", obj)
    if hasattr(data, "model_dump"):
        return data.model_dump()
    return data

@router.post(
    "/create",
    response_model=StandardResponse,
    status_code=status.HTTP_201_CREATED,
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "examples": {
                        "single": {
                            "summary": "Create a test case",
                            "value": {
                                "project_id": 1,
                                "name": "Short text",
                                "inputs": {"text": "Hello world"},
                                "expected_outputs": {"summary": "Hello world."},
                                "tags": ["smoke"],
                                "is_golden": True
                            }
                        }
                    }
                }
            }
        },
        "responses": {
            "201": {
                "description": "Test case created",
                "content": {
                    "application/json": {
                        "examples": {
                            "created": {
                                "summary": "Created test case",
                                "value": {
                                    "success": True,
                                    "data": {
                                        "id": 101,
                                        "project_id": 1,
                                        "name": "Short text",
                                        "is_golden": True,
                                        "created_at": "2024-09-20T10:00:00"
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
)
async def create_test_case(
    test_case_data: TestCaseCreate,
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    security_config: SecurityConfig = Depends(get_security_config),
    user_context: dict = Depends(get_prompt_studio_user)
) -> StandardResponse:
    """
    Create a new test case.

    Args:
        test_case_data: Test case creation data
        db: Database instance
        security_config: Security configuration
        user_context: Current user context

    Returns:
        Created test case details
    """
    try:
        # Enforce project write access
        await _prompt_studio_deps.require_project_write_access(test_case_data.project_id, user_context=user_context, db=db)

        capture = test_case_data.review_capture
        if capture is not None:
            authoritative_prompt_project(db, capture.source_prompt_id, compatibility_project_id=test_case_data.project_id)
            row = db.create_reviewed_case(
                test_case_data.project_id, test_case_data.model_dump(exclude={"review_capture"}, mode="json"),
                capture.model_dump(mode="json"), creator=str(user_context["user_id"]),
                limit=security_config.max_test_cases,
            )
            return StandardResponse(success=True, data=ReviewedCaseSummary(**row))

        # Check test case limit
        manager = _test_case_manager.TestCaseManager(db)
        current_count = manager.get_test_case_stats(test_case_data.project_id)["total"]

        if current_count >= security_config.max_test_cases:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Project has reached maximum of {security_config.max_test_cases} test cases"
            )

        # Create test case
        test_case = manager.create_test_case(
            project_id=test_case_data.project_id,
            name=test_case_data.name,
            description=test_case_data.description,
            inputs=test_case_data.inputs,
            expected_outputs=test_case_data.expected_outputs,
            tags=test_case_data.tags,
            is_golden=test_case_data.is_golden,
            signature_id=test_case_data.signature_id
        )

        logger.info(f"User {user_context['user_id']} created test case: {test_case.get('name', 'Unnamed')}")

        return StandardResponse(
            success=True,
            data=TestCaseResponse(**test_case)
        )

    except InputError as e:
        raise map_db_error_to_http(e, not_found_substrings=("Source prompt not found",)) from e
    except ConflictError as e:
        logger.warning("Conflict creating test case")
        raise map_db_error_to_http(
            e,
            conflict_detail="Test case already exists",
        ) from e
    except DatabaseError as e:
        logger.error("Database error creating test case")
        raise map_db_error_to_http(e, default_detail="Failed to create test case") from e

@router.post(
    "/bulk",
    response_model=StandardResponse,
    status_code=status.HTTP_201_CREATED,
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "examples": {
                        "bulk": {
                            "summary": "Bulk create",
                            "value": {
                                "project_id": 1,
                                "test_cases": [
                                    {"name": "Short", "inputs": {"text": "Hi"}, "expected_outputs": {"summary": "Hi."}},
                                    {"name": "Long", "inputs": {"text": "..."}}
                                ]
                            }
                        }
                    }
                }
            }
        },
        "responses": {
            "201": {
                "description": "Bulk created",
                "content": {
                    "application/json": {
                        "examples": {
                            "created": {
                                "summary": "Bulk response",
                                "value": {"success": True, "data": [{"id": 102}, {"id": 103}]}
                            }
                        }
                    }
                }
            }
        }
    }
)
async def create_bulk_test_cases(
    bulk_data: TestCaseBulkCreate,
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    security_config: SecurityConfig = Depends(get_security_config),
    user_context: dict = Depends(get_prompt_studio_user)
) -> StandardResponse:
    """
    Create multiple test cases at once.

    Args:
        bulk_data: Bulk test case creation data
        db: Database instance
        security_config: Security configuration
        user_context: Current user context

    Returns:
        List of created test cases
    """
    try:
        # Enforce project write access
        await _prompt_studio_deps.require_project_write_access(bulk_data.project_id, user_context=user_context, db=db)

        manager = _test_case_manager.TestCaseManager(db)

        # Check test case limit
        current_count = manager.get_test_case_stats(bulk_data.project_id)["total"]
        new_total = current_count + len(bulk_data.test_cases)

        if new_total > security_config.max_test_cases:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Would exceed maximum of {security_config.max_test_cases} test cases"
            )

        # Create test cases
        serialized_cases: list[dict[str, Any]] = []
        for tc in bulk_data.test_cases:
            try:
                serialized_cases.append(model_dump_compat(tc))
            except TypeError:
                encoded_case = jsonable_encoder(tc)
                if not isinstance(encoded_case, dict):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Invalid test case payload"
                    ) from None
                serialized_cases.append(encoded_case)

        test_cases = manager.create_bulk_test_cases(
            project_id=bulk_data.project_id,
            test_cases=serialized_cases,
            signature_id=bulk_data.signature_id
        )

        logger.info(f"User {user_context['user_id']} created {len(test_cases)} test cases in bulk")

        return StandardResponse(
            success=True,
            data=[TestCaseResponse(**tc) for tc in test_cases]
        )

    except InputError as e:
        raise map_db_error_to_http(e, input_detail_attr="safe_message") from e
    except DatabaseError as e:
        logger.error("Database error creating bulk test cases")
        raise map_db_error_to_http(e, default_detail="Failed to create test cases") from e

@router.get(
    "/list/{project_id}",
    response_model=PageListResponse,
    openapi_extra={
        "responses": {
            "200": {
                "description": "Test cases",
                "content": {
                    "application/json": {
                        "examples": {
                            "list": {
                                "summary": "Cases",
                                "value": {
                                    "success": True,
                                    "data": [
                                        {"id": 101, "name": "Short text"}
                                    ],
                                    "metadata": {
                                        "page": 1,
                                        "per_page": 20,
                                        "total": 1,
                                        "total_pages": 1
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
)
async def list_test_cases(
    project_id: int = Path(..., description="Project ID"),
    page: int = Query(1, ge=1, description="Page number"),
    per_page: int = Query(20, ge=1, le=100, description="Items per page"),
    is_golden: Optional[bool] = Query(None, description="Filter by golden status"),
    tags: Optional[str] = Query(None, description="Comma-separated tags to filter"),
    search: Optional[str] = Query(None, description="Search in name and description"),
    signature_id: Optional[int] = Query(None, description="Filter by signature"),
    _: bool = Depends(require_project_access),
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    family_prompt_id: Optional[int] = None,
) -> PageListResponse:
    """
    List test cases in a project.

    Args:
        project_id: Project ID
        page: Page number
        per_page: Items per page
        is_golden: Filter by golden status
        tags: Filter by tags
        search: Search query
        signature_id: Filter by signature
        db: Database instance

    Returns:
        Paginated list of test cases
    """
    try:
        manager = _test_case_manager.TestCaseManager(db)

        # Parse tags
        tag_list = None
        if tags:
            tag_list = [t.strip() for t in tags.split(",") if t.strip()]

        # Get test cases
        family_filter = {}
        if family_prompt_id is not None:
            source, _project_id = authoritative_prompt_project(db, family_prompt_id, compatibility_project_id=project_id)
            if not source.get("family_uuid"):
                raise HTTPException(status_code=409, detail="The selected prompt family is unavailable")
            family_filter["family_uuid"] = source["family_uuid"]
        result = manager.list_test_cases(
            project_id=project_id,
            **family_filter,
            signature_id=signature_id,
            is_golden=is_golden,
            tags=tag_list,
            search=search,
            page=page,
            per_page=per_page,
            return_pagination=True
        )

        return PageListResponse(
            success=True,
            data=[ReviewedCaseSummary(**tc) if tc.get("grading_mode") else TestCaseResponse(**tc)
                  for tc in result["test_cases"]],
            metadata=result["pagination"],
            pagination=build_page_pagination_meta(
                page=result["pagination"]["page"],
                per_page=result["pagination"]["per_page"],
                total=result["pagination"]["total"],
                total_pages=result["pagination"]["total_pages"],
            ),
        )

    except HTTPException:
        raise
    except DatabaseError as e:
        detail = "Failed to list test cases"
        logger.error("Database error listing test cases")
        raise map_db_error_to_http(e, default_detail=detail) from e
    except Exception as e:  # noqa: BLE001
        logger.error("Unexpected error listing test cases")
        detail = "Failed to list test cases"
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=detail,
        ) from e

@router.get("/get/{test_case_id}", response_model=StandardResponse, openapi_extra={
    "responses": {"200": {"description": "Test case", "content": {"application/json": {"examples": {"get": {"summary": "Case", "value": {"success": True, "data": {"id": 101, "name": "Short text", "is_golden": True}}}}}}}}
})
async def get_test_case(
    test_case_id: int = Path(..., description="Test case ID"),
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    user_context: dict = Depends(get_prompt_studio_user)
) -> StandardResponse:
    """
    Get a specific test case by ID.

    Args:
        test_case_id: Test case ID
        db: Database instance

    Returns:
        Test case details
    """
    try:
        manager = _test_case_manager.TestCaseManager(db)
        test_case = manager.get_test_case(test_case_id)

        if not test_case:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Test case {test_case_id} not found"
            )

        # Check project access
        await _prompt_studio_deps.require_project_access(test_case["project_id"], user_context=user_context, db=db)
        if test_case.get("grading_mode"):
            detail = db.get_reviewed_case_detail(test_case_id)
            if detail is None:
                raise HTTPException(status_code=404, detail="Test case not found")
            return StandardResponse(success=True, data=ReviewedCaseResponse(**detail))

        return StandardResponse(
            success=True,
            data=TestCaseResponse(**test_case)
        )

    except DatabaseError as e:
        logger.error("Database error getting test case")
        raise map_db_error_to_http(e, default_detail="Failed to get test case") from e

@router.put("/update/{test_case_id}", response_model=StandardResponse, openapi_extra={
    "responses": {
        "200": {"description": "Test case updated", "content": {"application/json": {"examples": {"updated": {"summary": "Updated case", "value": {"success": True, "data": {"id": 101, "name": "Short text (v2)", "is_golden": True}}}}}}},
        "404": {"description": "Not found"}
    }
})
async def update_test_case(
    test_case_id: int = Path(..., description="Test case ID"),
    updates: TestCaseUpdate = ...,
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    user_context: dict = Depends(get_prompt_studio_user)
) -> StandardResponse:
    """
    Update a test case.

    Args:
        test_case_id: Test case ID
        updates: Fields to update
        db: Database instance
        user_context: Current user context

    Returns:
        Updated test case details
    """
    try:
        manager = _test_case_manager.TestCaseManager(db)

        # Get test case to check project
        test_case = manager.get_test_case(test_case_id)
        if not test_case:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Test case {test_case_id} not found"
            )

        # Check project access
        await _prompt_studio_deps.require_project_write_access(test_case["project_id"], user_context=user_context, db=db)

        # Update test case
        try:
            update_data = model_dump_compat(updates, exclude_none=True)
        except TypeError:
            encoded_update = jsonable_encoder(updates)
            update_data = (
                {k: v for k, v in encoded_update.items() if v is not None}
                if isinstance(encoded_update, dict)
                else {}
            )

        if "expected_outputs" in update_data and test_case.get("grading_mode"):
            expectation = update_data["expected_outputs"]
            answer = expectation.get("response")
            if test_case["grading_mode"] == "exact_response" and not (isinstance(answer, str) and answer.strip()):
                raise HTTPException(status_code=422, detail="A reviewed exact case needs a reference answer")
            if test_case["grading_mode"] == "human_review" and expectation:
                raise HTTPException(status_code=422, detail="A human-review case accepts no expected output")
        updated = manager.update_test_case(test_case_id, update_data)

        logger.info(f"User {user_context['user_id']} updated test case {test_case_id}")

        return StandardResponse(
            success=True,
            data=TestCaseResponse(**updated)
        )

    except InputError as e:
        raise map_db_error_to_http(
            e,
            input_status_code=status.HTTP_404_NOT_FOUND,
        ) from e
    except DatabaseError as e:
        logger.error("Database error updating test case")
        raise map_db_error_to_http(
            e,
            default_detail="Failed to update test case",
        ) from e

@router.delete("/delete/{test_case_id}", response_model=StandardResponse, openapi_extra={
    "responses": {
        "200": {"description": "Deleted", "content": {"application/json": {"examples": {"deleted": {"value": {"success": True, "data": {"message": "Test case soft deleted"}}}}}}},
        "404": {"description": "Not found"}
    }
})
async def delete_test_case(
    test_case_id: int = Path(..., description="Test case ID"),
    permanent: bool = Query(False, description="Permanently delete"),
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    user_context: dict = Depends(get_prompt_studio_user)
) -> StandardResponse:
    """
    Delete a test case.

    Args:
        test_case_id: Test case ID
        permanent: If True, permanently delete
        db: Database instance
        user_context: Current user context

    Returns:
        Success response
    """
    try:
        manager = _test_case_manager.TestCaseManager(db)

        # Get test case to check project
        test_case = manager.get_test_case(test_case_id)
        if not test_case:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Test case {test_case_id} not found"
            )

        # Check project access
        await _prompt_studio_deps.require_project_write_access(test_case["project_id"], user_context=user_context, db=db)

        # Delete test case
        success = manager.delete_test_case(test_case_id, hard_delete=permanent)

        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Test case not found or already deleted"
            )

        logger.info(
            f"User {user_context['user_id']} {'permanently' if permanent else 'soft'} "
            f"deleted test case {test_case_id}"
        )

        return StandardResponse(
            success=True,
            data={"message": f"Test case {'permanently' if permanent else 'soft'} deleted"}
        )

    except DatabaseError as e:
        logger.error("Database error deleting test case")
        raise map_db_error_to_http(e, default_detail="Failed to delete test case") from e

########################################################################################################################
# Import/Export Endpoints

@router.post(
    "/import",
    response_model=StandardResponse,
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "examples": {
                        "json": {
                            "summary": "Import from JSON",
                            "value": {
                                "project_id": 1,
                                "format": "json",
                                "data": '[{"name":"Short","inputs":{"text":"Hi"}}]',
                                "auto_generate_names": True
                            }
                        },
                        "csv": {
                            "summary": "Import from CSV (inline string)",
                            "value": {
                                "project_id": 1,
                                "format": "csv",
                                "data": 'name,inputs,expected_outputs\nShort,"{""text"":""Hi""}","{""summary"":""Hi.""}"'
                            }
                        }
                    }
                }
            }
        },
        "responses": {
            "200": {
                "description": "Import result",
                "content": {
                    "application/json": {
                        "examples": {
                            "result": {
                                "summary": "Imported count",
                                "value": {"success": True, "data": {"imported": 2, "errors": [], "total_test_cases": 10}}
                            }
                        }
                    }
                }
            }
        }
    }
)
async def import_test_cases(
    import_data: TestCaseImportRequest,
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    security_config: SecurityConfig = Depends(get_security_config),
    user_context: dict = Depends(get_prompt_studio_user)
) -> StandardResponse:
    """
    Import test cases from CSV or JSON.

    Args:
        import_data: Import request data
        db: Database instance
        security_config: Security configuration
        user_context: Current user context

    Returns:
        Import results
    """
    try:
        # Ensure write access
        await _prompt_studio_deps.require_project_write_access(import_data.project_id, user_context=user_context, db=db)

        manager = _test_case_manager.TestCaseManager(db)
        io_manager = _test_case_io.TestCaseIO(manager)

        # Check test case limit
        current_count = manager.get_test_case_stats(import_data.project_id)["total"]

        # Import based on format
        if import_data.format == "csv":
            imported, errors = io_manager.import_from_csv(
                project_id=import_data.project_id,
                csv_data=import_data.data,
                signature_id=import_data.signature_id,
                auto_generate_names=import_data.auto_generate_names
            )
        else:  # json
            imported, errors = io_manager.import_from_json(
                project_id=import_data.project_id,
                json_data=import_data.data,
                signature_id=import_data.signature_id,
                auto_generate_names=import_data.auto_generate_names
            )

        # Check if we exceeded the limit
        new_total = current_count + imported
        if new_total > security_config.max_test_cases:
            logger.warning("Import would exceed test case limit")

        logger.info(f"User {user_context['user_id']} imported {imported} test cases")

        return StandardResponse(
            success=True,
            data={
                "imported": imported,
                "errors": errors,
                "total_test_cases": new_total
            }
        )

    except HTTPException:
        raise
    except (DatabaseError, InputError, ConflictError) as e:
        logger.error("Error importing test cases")
        raise map_db_error_to_http(
            e,
            default_detail="Failed to import test cases",
        ) from e
    except PROMPT_STUDIO_TEST_CASE_EXCEPTIONS as e:
        logger.error("Error importing test cases")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to import test cases"
        ) from e


@router.post(
    "/import/csv-upload",
    response_model=StandardResponse,
    openapi_extra={
        "requestBody": {
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "project_id": {"type": "integer"},
                            "signature_id": {"type": "integer"},
                            "auto_generate_names": {"type": "boolean"},
                            "file": {"type": "string", "format": "binary"}
                        },
                        "required": ["project_id", "file"]
                    }
                }
            }
        },
        "responses": {
            "200": {
                "description": "Import result",
                "content": {
                    "application/json": {
                        "examples": {
                            "result": {
                                "summary": "CSV Import",
                                "value": {"success": True, "data": {"imported": 3, "errors": [], "total_test_cases": 15}}
                            }
                        }
                    }
                }
            }
        }
    }
)
async def import_test_cases_csv_upload(
    project_id: int = Form(...),
    file: UploadFile = File(...),
    signature_id: Optional[int] = Form(None),
    auto_generate_names: bool = Form(True),
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    security_config: SecurityConfig = Depends(get_security_config),
    user_context: dict = Depends(get_prompt_studio_user)
) -> StandardResponse:
    """Import test cases from a CSV file upload (multipart/form-data)."""
    try:
        await _prompt_studio_deps.require_project_write_access(project_id, user_context=user_context, db=db)

        # Read file content with bounded chunked cap before initializing managers
        import os

        try:
            max_import_bytes = int(os.getenv("PROMPT_STUDIO_IMPORT_MAX_BYTES", str(10 * 1024 * 1024)))
            if max_import_bytes <= 0:
                max_import_bytes = 10 * 1024 * 1024
        except ValueError:
            max_import_bytes = 10 * 1024 * 1024
        chunks: list[bytes] = []
        total_bytes = 0
        chunk_size = 65_536
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_import_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="CSV upload exceeds maximum allowed size",
                )
            chunks.append(chunk)
        content_bytes = b"".join(chunks)

        manager = _test_case_manager.TestCaseManager(db)
        io_manager = _test_case_io.TestCaseIO(manager)
        try:
            csv_text = content_bytes.decode("utf-8")
        except UnicodeDecodeError:
            csv_text = content_bytes.decode("latin-1")

        imported, errors = io_manager.import_from_csv(
            project_id=project_id,
            csv_data=csv_text,
            signature_id=signature_id,
            auto_generate_names=auto_generate_names
        )

        # Count current total
        current_total = manager.get_test_case_stats(project_id)["total"]

        return StandardResponse(
            success=True,
            data={
                "imported": imported,
                "errors": errors,
                "total_test_cases": current_total
            }
        )
    except HTTPException:
        raise
    except (DatabaseError, InputError, ConflictError) as e:
        logger.error("Error importing test cases via upload")
        raise map_db_error_to_http(
            e,
            default_detail="Failed to import CSV test cases",
        ) from e
    except PROMPT_STUDIO_TEST_CASE_EXCEPTIONS as e:
        logger.error("Error importing test cases via upload")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to import CSV test cases") from e


@router.get(
    "/import/template",
    response_class=Response,
    openapi_extra={
        "responses": {
            "200": {
                "description": "CSV template",
                "content": {
                    "text/csv": {
                        "examples": {
                            "template": {
                                "summary": "CSV template example",
                                "value": "name,description,input.text,expected.summary,tags,is_golden\n"
                            }
                        }
                    }
                }
            }
        }
    }
)
async def get_csv_import_template(
    signature_id: Optional[int] = Query(None, description="Optional signature id to derive input/output columns") ,
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    user_context: dict = Depends(get_prompt_studio_user)
) -> Response:
    """Download a CSV template for test case import.

    If a signature_id is provided, the template will include input.* and expected.*
    columns derived from the signature schemas. Otherwise, a minimal template is returned.
    """
    try:
        manager = _test_case_manager.TestCaseManager(db)
        io_manager = _test_case_io.TestCaseIO(manager)
        csv_text = io_manager.generate_csv_template(signature_id=signature_id)
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=prompt_studio_test_cases_template.csv"}
        )
    except HTTPException:
        raise
    except (DatabaseError, InputError, ConflictError) as e:
        logger.error("Failed to generate CSV template")
        raise map_db_error_to_http(
            e,
            default_detail="Failed to generate CSV template",
        ) from e
    except PROMPT_STUDIO_TEST_CASE_EXCEPTIONS as e:
        logger.error("Failed to generate CSV template")
        raise HTTPException(status_code=500, detail="Failed to generate CSV template") from e

# Compatibility: run test cases endpoint returning {"results": [...]}
@router.post("/run")
async def run_test_cases_simple(
    payload: RunTestCasesSimpleRequest,
    request: Request,
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    user_context: dict = Depends(get_prompt_studio_user)
) -> dict[str, Any]:
    prompt_id = int(payload.prompt_id)
    _, project_id = authoritative_prompt_project(
        db,
        prompt_id,
        compatibility_project_id=payload.project_id,
    )
    await _prompt_studio_deps.require_project_access(project_id, user_context=user_context, db=db)
    test_case_ids = require_test_cases_in_project(
        db,
        payload.test_case_ids or [],
        project_id,
    )

    manager = _test_case_manager.TestCaseManager(db)
    provider = payload.provider
    requested_model = payload.model

    try:
        runtime_user_id, team_ids, org_ids, trusted_base_url_override = (
            _byok_helpers.derive_trusted_credential_scope(request, None)
        )
    except ByokResolutionError as exc:
        raise_detached_error(_credential_http_exception(exc))
    except (RuntimeError, TypeError, ValueError):
        raise_detached_error(
            HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "credential_store_unavailable",
                    "message": "Provider credentials are unavailable.",
                },
            )
        )
    if runtime_user_id is None:
        try:
            runtime_user_id = int(user_context.get("user_id"))
        except (AttributeError, TypeError, ValueError):
            runtime_user_id = None

    try:
        credential_runtime = _provider_credential_runtime.ProviderCredentialRuntime(
            user_id=runtime_user_id,
            team_ids=team_ids,
            org_ids=org_ids,
            trusted_base_url_override=trusted_base_url_override,
            override_snapshot_resolver=capture_provider_override_call_snapshot,
        )
    except (RuntimeError, ValueError):
        raise_detached_error(
            HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "credential_store_unavailable",
                    "message": "Provider credentials are unavailable.",
                },
            )
        )

    try:
        try:
            credentials = await credential_runtime.resolve(
                provider,
                model=requested_model,
            )
        except ByokResolutionError as exc:
            raise_detached_error(_credential_http_exception(exc))
        except (RuntimeError, ValueError):
            raise_detached_error(
                HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={
                        "error_code": "credential_store_unavailable",
                        "message": "Provider credentials are unavailable.",
                    },
                )
            )

        app_config = credentials.app_config or {}
        model = requested_model or configured_provider_model_from_snapshot(
            provider,
            app_config,
        )
        if not model:
            raise_detached_error(
                HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error_code": "provider_configuration_invalid",
                        "message": "The configured provider model is unavailable.",
                    },
                )
            )
        if _provider_metadata.provider_requires_api_key(provider) and not provider_auth_is_resolved(
            provider,
            api_key=credentials.api_key,
            app_config=app_config,
            credentials_resolved=credentials.credentials_resolved,
        ):
            raise_detached_error(
                HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={
                        "error_code": "missing_provider_credentials",
                        "message": "Provider credentials are unavailable.",
                    },
                )
            )

        async def _mark_provider_success() -> None:
            await mark_provider_credential_used(credential_runtime, credentials)

        results = await manager.run_batch_tests(
            prompt_id=prompt_id,
            test_case_ids=test_case_ids,
            model=model,
            provider=provider,
            api_key_override=credentials.api_key,
            app_config=app_config,
            credentials_resolved=True,
            provider_credentials=credentials,
            strict_provider_errors=True,
            on_provider_success=_mark_provider_success,
        )
        return {"results": results}
    except StructuredPromptAssemblyError as exc:
        if exc.code != "missing_required_variable":
            raise
        raise_detached_error(
            HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "missing_required_variable",
                    "message": "Required prompt inputs are missing or empty.",
                },
            )
        )
    finally:
        await await_owned_worker(credential_runtime.close())

@router.post(
    "/export/{project_id}",
    response_model=StandardResponse,
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "examples": {
                        "json": {
                            "summary": "Export as JSON",
                            "value": {
                                "format": "json",
                                "include_golden_only": False,
                                "tag_filter": ["smoke"]
                            }
                        }
                    }
                }
            }
        },
        "responses": {
            "200": {
                "description": "Export payload",
                "content": {
                    "application/json": {
                        "examples": {
                            "json": {
                                "summary": "JSON export",
                                "value": {"success": True, "data": {"format": "json", "data": [{"name": "Short"}]}}
                            }
                        }
                    }
                }
            }
        }
    }
)
async def export_test_cases(
    project_id: int = Path(..., description="Project ID"),
    export_request: TestCaseExportRequest = ...,
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    user_context: dict = Depends(get_prompt_studio_user)
) -> StandardResponse:
    """
    Export test cases to CSV or JSON.

    Args:
        project_id: Project ID
        export_request: Export configuration
        db: Database instance

    Returns:
        Exported data
    """
    try:
        # Ensure read access
        await _prompt_studio_deps.require_project_access(project_id, user_context=user_context, db=db)

        manager = _test_case_manager.TestCaseManager(db)
        io_manager = _test_case_io.TestCaseIO(manager)

        # Export based on format
        if export_request.format == "csv":
            data = io_manager.export_to_csv(
                project_id=project_id,
                include_golden_only=export_request.include_golden_only,
                tag_filter=export_request.tag_filter
            )
        else:  # json
            data = io_manager.export_to_json(
                project_id=project_id,
                include_golden_only=export_request.include_golden_only,
                tag_filter=export_request.tag_filter
            )

        return StandardResponse(
            success=True,
            data={
                "format": export_request.format,
                "data": data,
                "content_type": "text/csv" if export_request.format == "csv" else "application/json"
            }
        )

    except HTTPException:
        raise
    except (DatabaseError, InputError, ConflictError) as e:
        logger.error("Error exporting test cases")
        raise map_db_error_to_http(
            e,
            default_detail="Failed to export test cases",
        ) from e
    except PROMPT_STUDIO_TEST_CASE_EXCEPTIONS as e:
        logger.error("Error exporting test cases")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to export test cases"
        ) from e

########################################################################################################################
# Generation Endpoints

async def _rl_generate(
    user_context: dict = Depends(get_prompt_studio_user),
    security_config: SecurityConfig = Depends(get_security_config),
) -> bool:
    return await check_rate_limit("generate", user_context=user_context, security_config=security_config)


@router.post(
    "/generate",
    response_model=StandardResponse,
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "examples": {
                        "diverse": {
                            "summary": "Generate cases (diverse)",
                            "value": {
                                "project_id": 1,
                                "signature_id": 2,
                                "num_cases": 5,
                                "generation_strategy": "diverse"
                            }
                        }
                    }
                }
            }
        },
        "responses": {
            "200": {
                "description": "Generated test cases",
                "content": {
                    "application/json": {
                        "examples": {
                            "generated": {
                                "summary": "Generated examples",
                                "value": {"success": True, "data": [{"id": 110, "is_generated": True}]}
                            }
                        }
                    }
                }
            }
        }
    }
)
async def generate_test_cases(
    generate_request: TestCaseGenerateRequest,
    _rate: bool = Depends(_rl_generate),
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    security_config: SecurityConfig = Depends(get_security_config),
    user_context: dict = Depends(get_prompt_studio_user)
) -> StandardResponse:
    """
    Auto-generate test cases.

    Args:
        generate_request: Generation configuration
        db: Database instance
        security_config: Security configuration
        user_context: Current user context

    Returns:
        Generated test cases
    """
    try:
        # Enforce project write access
        await _prompt_studio_deps.require_project_write_access(generate_request.project_id, user_context=user_context, db=db)

        manager = _test_case_manager.TestCaseManager(db)
        generator = _test_case_generator.TestCaseGenerator(manager)

        # Check test case limit
        current_count = manager.get_test_case_stats(generate_request.project_id)["total"]
        new_total = current_count + generate_request.num_cases

        if new_total > security_config.max_test_cases:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Would exceed maximum of {security_config.max_test_cases} test cases"
            )

        # Generate based on strategy
        description = (generate_request.base_on_description or "").strip() or None
        if not description and generate_request.prompt_id is not None:
            ref_prompt = db.get_prompt(generate_request.prompt_id)
            if ref_prompt and ref_prompt.get("project_id") == generate_request.project_id:
                parts = [
                    str(ref_prompt.get("name") or "").strip(),
                    str(ref_prompt.get("system_prompt") or "").strip(),
                    str(ref_prompt.get("user_prompt") or "").strip(),
                ]
                description = "\n".join(p for p in parts if p)[:2000] or None

        if generate_request.generation_strategy == "diverse" and generate_request.signature_id:
            generated = generator.generate_diverse_cases(
                project_id=generate_request.project_id,
                signature_id=generate_request.signature_id,
                num_cases=generate_request.num_cases
            )
        elif description:
            generated = generator.generate_from_description(
                project_id=generate_request.project_id,
                description=description,
                num_cases=generate_request.num_cases,
                signature_id=generate_request.signature_id,
                prompt_id=generate_request.prompt_id
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Must provide signature_id, prompt_id, or base_on_description"
            )

        logger.info(f"User {user_context['user_id']} generated {len(generated)} test cases")

        return StandardResponse(
            success=True,
            data=[TestCaseResponse(**tc) for tc in generated]
        )

    except ValueError as e:
        logger.warning("Invalid test case generation request")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid test case generation request"
        ) from e
    except HTTPException:
        raise
    except (DatabaseError, InputError, ConflictError) as e:
        logger.error("Error generating test cases")
        raise map_db_error_to_http(
            e,
            default_detail="Failed to generate test cases",
        ) from e
    except PROMPT_STUDIO_TEST_CASE_EXCEPTIONS as e:
        logger.error("Error generating test cases")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate test cases"
        ) from e
