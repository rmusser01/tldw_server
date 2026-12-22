"""Application-scoped image dispatch preserves preflight and cleanup boundaries."""

import asyncio
import base64
import traceback
from contextlib import AsyncExitStack, nullcontext
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from tldw_Server_API.app.core.Image_Search.admission import admit
from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError, ImageSearchRequest
from tldw_Server_API.app.core.Resource_Governance.governor import MemoryResourceGovernor
from tldw_Server_API.app.core.Resource_Governance.policy_loader import PolicyLoader
from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage
from tldw_Server_API.tests.Image_Search.test_config import CONTEXT, setup_backend
from tldw_Server_API.tests.Image_Search.test_images import image_bytes
from tldw_Server_API.tests.Image_Search.test_staging import staging as staging


@pytest.fixture
async def service(tmp_path):
    from tldw_Server_API.app.core.Image_Search.service import ImageSearchService

    config, facts = setup_backend(max_results=5)
    loader = PolicyLoader(Path(__file__).parents[2] / "Config_Files/resource_governor_policies.yaml")
    await loader.load_once()
    submissions = []

    async def adapter(operation, request, selection, image, submission_url, *, client, config):
        submissions.append((operation, selection.limit, image.data, submission_url))
        return {"results": [{"title": "Source", "page_url": "https://source.example/page"}]}

    async def authorize(operation, context):
        return True

    async with httpx.AsyncClient() as source, httpx.AsyncClient() as provider:
        instance = ImageSearchService(
            backends={"b": config},
            defaults={"sources": "b"},
            adapters={"b": adapter},
            capabilities=lambda: {"b": facts},
            governor=MemoryResourceGovernor(policy_loader=loader),
            policy_loader=lambda: loader,
            source_client=source,
            provider_client=provider,
            storage=FileSystemStorage(tmp_path / "blobs"),
            media_db_factory=lambda context: nullcontext(None),
            authorize=authorize,
            single_worker=True,
            private_submission="direct",
        )
        yield instance, submissions, config, loader


def inline(**options):
    return ImageSearchRequest(image_base64=base64.b64encode(image_bytes()).decode(), mime_type="image/png", **options)


async def test_shared_service_uses_selected_limit_and_original_bytes(service):
    instance, submissions, _, _ = service
    result = await instance.search("sources", inline(), CONTEXT)
    assert result.result_count == 1
    assert submissions == [("sources", 5, image_bytes(), None)]


async def test_search_emits_only_safe_operation_backend_count_latency_context(service):
    from loguru import logger

    instance, _, _, _ = service
    records = []
    sink = logger.add(lambda message: records.append(message.record), format="{message}")
    try:
        await instance.search("sources", inline(), CONTEXT)
    finally:
        logger.remove(sink)
    extra = next(record["extra"] for record in records if record["message"] == "Image search completed")
    assert set(extra) == {"operation", "backend", "result_count", "duration_ms"}
    assert extra["operation"] == "sources" and extra["backend"] == "b" and extra["result_count"] == 1


async def test_actual_quota_denial_forwards_only_safe_retry_delay(service):
    instance, submissions, _, _ = service
    for _ in range(10):
        await instance.search("sources", inline(), CONTEXT)
    with pytest.raises(ImageSearchError) as error:
        await instance.search("sources", inline(), CONTEXT)
    assert error.value.reason_code == "rate_limited"
    assert 0 <= error.value.retry_after_seconds <= 3600
    assert len(submissions) == 10


@pytest.mark.parametrize("maximum_bytes,maximum_pixels", [(1, 16000000), (3145728, 1)])
async def test_service_limits_narrow_discovery_and_reject_before_provider(service, maximum_bytes, maximum_pixels):
    from tldw_Server_API.app.core.Image_Search.contracts import IMAGE_MIME_TYPES, ImageLimits

    instance, submissions, _, _ = service
    instance.service_limits = ImageLimits(maximum_bytes, maximum_pixels, IMAGE_MIME_TYPES)
    inventory = await instance.backends(CONTEXT)
    assert all(
        method.max_image_bytes <= maximum_bytes and method.max_image_pixels <= maximum_pixels
        for method in inventory[0].submission_methods.values()
    )
    with pytest.raises(ImageSearchError) as error:
        await instance.search("sources", inline(), CONTEXT)
    assert error.value.reason_code == "image_limit_exceeded"
    assert submissions == []


async def test_actual_database_policy_reload_revokes_unsafe_admission(service, staging):
    from datetime import datetime, timezone

    from tldw_Server_API.app.core.Resource_Governance.authnz_policy_store import AuthNZPolicyStore
    from tldw_Server_API.app.core.Resource_Governance.seed_helpers import seed_rg_policies_sqlite

    instance, submissions, _, file_loader = service
    _, dal, _, _ = staging
    records = [
        {
            "id": name,
            "payload": dict(file_loader.get_policy(name)),
            "version": 1,
            "updated_at": datetime.now(timezone.utc),
        }
        for name in ("image_search.requests", "image_search.backend")
    ]
    await seed_rg_policies_sqlite(dal.pool, records)
    loader = PolicyLoader(file_loader._path, store=AuthNZPolicyStore(pool=dal.pool))
    await loader.load_once()
    instance.policy_loader = lambda: loader
    instance.governor = MemoryResourceGovernor(policy_loader=loader)
    await instance.search("sources", inline(), CONTEXT)
    records[1]["payload"]["streams"] = {"max_concurrent": 3, "ttl_sec": 1}
    records[1]["version"] = 2
    await seed_rg_policies_sqlite(dal.pool, records)
    await loader.load_once()
    with pytest.raises(ImageSearchError) as error:
        await instance.search("sources", inline(), CONTEXT)
    assert error.value.reason_code == "backend_unavailable"
    assert len(submissions) == 1


async def test_revoked_grant_denies_before_acquisition_and_submission(service):
    instance, submissions, config, _ = service
    config.allowed_user_ids.clear()
    with pytest.raises(ImageSearchError) as exc:
        await instance.search("sources", inline(), CONTEXT)
    assert exc.value.reason_code == "backend_not_found"
    assert submissions == []


@pytest.mark.parametrize(
    "policy,patch",
    [
        ("image_search.backend", {"scopes": ["global"]}),
        ("image_search.backend", {"streams": {"max_concurrent": 3, "ttl_sec": 1}}),
        ("image_search.requests", {"fail_mode": "fallback_memory"}),
    ],
)
async def test_current_policy_must_be_safe_before_paid_work(service, policy, patch):
    instance, submissions, _, loader = service
    loader.get_policy(policy).update(patch)
    with pytest.raises(ImageSearchError) as exc:
        await instance.search("sources", inline(), CONTEXT)
    assert exc.value.reason_code == "backend_unavailable"
    assert submissions == []


async def test_mutated_request_is_revalidated_before_provider(service):
    instance, submissions, _, _ = service
    request = inline()
    request.limit = True
    with pytest.raises(ValidationError):
        await instance.search("sources", request, CONTEXT)
    assert submissions == []


async def test_adapter_exception_never_exposes_private_input_in_traceback(service):
    instance, _, _, _ = service

    async def broken(*args, **kwargs):
        raise RuntimeError("private-provider-body")

    instance.adapters["b"] = broken
    with pytest.raises(ImageSearchError) as exc:
        await instance.search("sources", inline(), CONTEXT)
    assert "private-provider-body" not in "".join(traceback.format_exception(exc.value))


async def test_operation_permission_is_additional_to_backend_grant(service):
    instance, submissions, _, _ = service

    async def deny(operation, context):
        return False

    instance.authorize = deny
    with pytest.raises(ImageSearchError) as exc:
        await instance.search("sources", inline(), CONTEXT)
    assert exc.value.reason_code == "permission_denied"
    assert submissions == []
    assert await instance.backends(CONTEXT) == []


def enable_staging(instance, config, staging):
    staged, _, _, _ = staging
    staged.quota_bytes = 10000
    instance.staging = staged
    instance.private_submission = "staged"
    config.input_limits.pop("image_base64")


@pytest.mark.parametrize("encoded", [False, True])
async def test_reflected_staging_token_is_removed_and_object_revoked(service, staging, encoded):
    instance, _, config, _ = service
    enable_staging(instance, config, staging)
    submitted = []

    async def reflect(operation, request, selection, image, submission_url, **kwargs):
        submitted.append(submission_url)
        if encoded:
            base, token = submission_url.rsplit("/", 1)
            submission_url = base + "/" + "".join(f"%{ord(char):02X}" for char in token)
        return {
            "results": [
                {"title": "Private", "page_url": submission_url},
                {"title": "Safe", "page_url": "https://source.example/safe"},
            ],
            "warnings": [{"code": "provider_note", "message": submission_url}],
        }

    instance.adapters["b"] = reflect
    result = await instance.search("sources", inline(), CONTEXT)
    token = submitted[0].rsplit("/", 1)[1]
    assert token not in result.model_dump_json()
    assert [entry.title for entry in result.results] == ["Safe"]
    with pytest.raises(ImageSearchError) as exc:
        await instance.staging.read(token)
    assert exc.value.reason_code == "staging_not_found"


@pytest.mark.parametrize(
    "privacy_omission,cleanup_failure,provider_code",
    [(False, True, "note"), (True, False, "note"), (True, True, "note"), (False, True, "sensitive_reference_omitted")],
)
async def test_final_warnings_preserve_insufficient_evidence_at_capacity(
    service, staging, monkeypatch, privacy_omission, cleanup_failure, provider_code
):
    instance, _, config, _ = service
    enable_staging(instance, config, staging)
    instance.defaults["identify"] = "b"

    async def payload(operation, request, selection, image, submission_url, **kwargs):
        results = [{"name": "Lamp", "entity_type": "object", "evidence": []}]
        if privacy_omission:
            results.append(
                {
                    "name": "Reflected",
                    "entity_type": "object",
                    "evidence": [{"title": "Secret", "page_url": submission_url}],
                }
            )
        return {"results": results, "warnings": [{"code": provider_code, "message": "note"} for _ in range(19)]}

    async def fail_revoke(token):
        raise RuntimeError("synthetic cleanup failure")

    instance.adapters["b"] = payload
    if cleanup_failure:
        monkeypatch.setattr(instance.staging, "revoke", fail_revoke)
    result = await instance.search("identify", inline(), CONTEXT)
    codes = [warning.code for warning in result.warnings]
    assert result.results == []
    assert "insufficient_identification_evidence" in codes
    assert ("cleanup_pending" in codes) is cleanup_failure
    if privacy_omission:
        assert "sensitive_reference_omitted" in codes
    assert len(codes) == 20 and result.truncated
    assert len(result.model_dump_json().encode()) <= 256 * 1024


@pytest.mark.parametrize("encoded", [False, True])
async def test_reflected_evidence_warning_keeps_safe_evidence_semantics(service, staging, encoded):
    instance, _, config, _ = service
    enable_staging(instance, config, staging)
    instance.defaults["identify"] = "b"
    tokens = []

    async def payload(operation, request, selection, image, submission_url, **kwargs):
        token = submission_url.rsplit("/", 1)[1]
        tokens.append(token)
        message = "".join(f"%{ord(char):02X}" for char in token) if encoded else token
        return {
            "results": [{"name": "Lamp", "entity_type": "object", "evidence": []}],
            "warnings": [{"code": "note", "message": "note"} for _ in range(19)]
            + [{"code": "insufficient_identification_evidence", "message": message}],
        }

    instance.adapters["b"] = payload
    result = await instance.search("identify", inline(), CONTEXT)
    codes = [warning.code for warning in result.warnings]
    assert result.results == []
    assert "insufficient_identification_evidence" in codes
    assert "sensitive_reference_omitted" in codes
    assert tokens[0] not in result.model_dump_json()
    assert len(codes) == 20 and result.truncated


async def test_cleanup_warning_reports_omitted_provider_warning(service, monkeypatch):
    instance, _, _, _ = service

    async def payload(*args, **kwargs):
        return {
            "results": [{"title": "Source", "page_url": "https://source.example/page"}],
            "warnings": [{"code": f"note_{i}", "message": "note"} for i in range(20)],
        }

    async def fail_release(handle):
        raise RuntimeError("synthetic cleanup failure")

    instance.adapters["b"] = payload
    monkeypatch.setattr(instance.governor, "release", fail_release)
    result = await instance.search("sources", inline(), CONTEXT)
    assert result.result_count == 1
    assert len(result.warnings) == 20 and result.truncated
    assert result.warnings[-1].code == "cleanup_pending"


async def test_final_warning_aggregation_reenforces_serialized_size(service, monkeypatch):
    instance, _, config, _ = service
    config.max_results = 25
    facts = instance.capabilities()["b"].model_copy(update={"max_results": 25})
    instance.capabilities = lambda: {"b": facts}
    prefix = "https://source.example/"

    async def payload(*args, **kwargs):
        return {
            "results": [
                {"title": str(i), "page_url": prefix + "x" * (8192 - len(prefix)), "image_url": prefix + "y" * 7000}
                for i in range(25)
            ],
            "warnings": [{"code": f"note_{i}", "message": "n" * 2000} for i in range(20)],
        }

    async def fail_release(handle):
        raise RuntimeError("synthetic cleanup failure")

    instance.adapters["b"] = payload
    monkeypatch.setattr(instance.governor, "release", fail_release)
    result = await instance.search("sources", inline(limit=25), CONTEXT)
    assert 0 < result.result_count < 25 and result.truncated
    assert [entry.title for entry in result.results] == [str(i) for i in range(result.result_count)]
    assert len(result.warnings) == 20
    assert len(result.model_dump_json().encode()) <= 256 * 1024


async def test_repeated_cancel_revokes_staging_and_releases_backend(service, staging):
    instance, _, config, _ = service
    enable_staging(instance, config, staging)
    entered = asyncio.Event()
    submitted = []

    async def pending(operation, request, selection, image, submission_url, **kwargs):
        submitted.append(submission_url)
        entered.set()
        await asyncio.Event().wait()

    instance.adapters["b"] = pending
    task = asyncio.create_task(instance.search("sources", inline(), CONTEXT))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(ImageSearchError):
        await instance.staging.read(submitted[0].rsplit("/", 1)[1])
    async with AsyncExitStack() as stack:
        for _ in range(3):
            await stack.enter_async_context(admit(instance.governor, CONTEXT, "b"))


async def test_success_survives_cleanup_crossing_execution_deadline(service, staging, monkeypatch):
    instance, _, config, _ = service
    enable_staging(instance, config, staging)
    execution = []
    timeout = asyncio.timeout

    def capture_timeout(seconds):
        scope = timeout(seconds)
        if seconds == 60:
            execution.append(scope)
        return scope

    monkeypatch.setattr(asyncio, "timeout", capture_timeout)
    adapter, revoke = instance.adapters["b"], instance.staging.revoke

    async def success(*args, **kwargs):
        result = await adapter(*args, **kwargs)
        execution[0].reschedule(asyncio.get_running_loop().time() + 0.01)
        return result

    async def delayed_revoke(token):
        await asyncio.sleep(max(0, execution[0].when() - asyncio.get_running_loop().time()) + 0.01)
        await revoke(token)

    instance.adapters["b"] = success
    monkeypatch.setattr(instance.staging, "revoke", delayed_revoke)
    result = await instance.search("sources", inline(), CONTEXT)
    assert result.result_count == 1 and result.results[0].title == "Source"
    assert not result.warnings
    async with AsyncExitStack() as stack:
        for _ in range(3):
            await stack.enter_async_context(admit(instance.governor, CONTEXT, "b"))


async def test_cleanup_budget_expiry_preserves_success_with_safe_warning(service, staging, monkeypatch):
    instance, _, config, _ = service
    enable_staging(instance, config, staging)

    async def stalled_revoke(token):
        await asyncio.Event().wait()

    monkeypatch.setattr(instance.staging, "revoke", stalled_revoke)
    # Exercise the actual shared ten-second cleanup budget, including lease exit.
    result = await asyncio.wait_for(instance.search("sources", inline(), CONTEXT), 12)
    assert result.result_count == 1 and result.results[0].title == "Source"
    assert [warning.model_dump() for warning in result.warnings] == [
        {"code": "cleanup_pending", "message": "Image cleanup remains pending"}
    ]


async def test_caller_cancellation_during_cleanup_still_revokes_and_releases(service, staging, monkeypatch):
    instance, submissions, config, _ = service
    enable_staging(instance, config, staging)
    entered, finish = asyncio.Event(), asyncio.Event()
    revoke = instance.staging.revoke

    async def paused_revoke(token):
        entered.set()
        await finish.wait()
        await revoke(token)

    monkeypatch.setattr(instance.staging, "revoke", paused_revoke)
    task = asyncio.create_task(instance.search("sources", inline(), CONTEXT))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(ImageSearchError):
        await instance.staging.read(submissions[0][3].rsplit("/", 1)[1])
    async with AsyncExitStack() as stack:
        for _ in range(3):
            await stack.enter_async_context(admit(instance.governor, CONTEXT, "b"))


async def test_inventory_resolves_defaults_and_current_permissions(service):
    instance, _, config, _ = service
    assert (await instance.backends(CONTEXT))[0].default_operations == ["sources"]
    instance.defaults["similar"] = "missing"
    assert (await instance.backends(CONTEXT))[0].default_operations == ["sources"]
    config.allowed_user_ids.clear()
    assert await instance.backends(CONTEXT) == []


async def test_overall_deadline_also_bounds_governor_topology_probe(service, monkeypatch):
    instance, submissions, _, _ = service
    timeout = asyncio.timeout
    monkeypatch.setattr(asyncio, "timeout", lambda seconds: timeout(0.01))

    async def pending():
        await asyncio.Event().wait()

    monkeypatch.setattr(instance.governor, "capabilities", pending)
    with pytest.raises(ImageSearchError) as exc:
        await asyncio.wait_for(instance.search("sources", inline(), CONTEXT), 0.1)
    assert exc.value.reason_code == "deadline_exceeded"
    assert submissions == []


async def test_role_grants_are_refreshed_for_search_and_discovery(service):
    instance, submissions, config, _ = service
    config.allowed_user_ids.clear()
    config.allowed_roles = ["researcher"]
    roles = frozenset({"researcher"})

    async def current_roles(user_id):
        assert user_id == CONTEXT.user_id
        return roles

    instance.roles_for_user = current_roles
    assert await instance.backends(CONTEXT)
    await instance.search("sources", inline(), CONTEXT)
    roles = frozenset()
    assert await instance.backends(CONTEXT) == []
    with pytest.raises(ImageSearchError):
        await instance.search("sources", inline(), CONTEXT)
    assert len(submissions) == 1


async def test_role_lookup_uses_existing_overall_deadline(service, monkeypatch):
    instance, submissions, _, _ = service
    timeout = asyncio.timeout
    monkeypatch.setattr(asyncio, "timeout", lambda seconds: timeout(0.01))

    async def current_roles(user_id):
        await asyncio.Event().wait()

    instance.roles_for_user = current_roles
    with pytest.raises(ImageSearchError) as error:
        await instance.search("sources", inline(), CONTEXT)
    assert error.value.reason_code == "deadline_exceeded"
    assert submissions == []


async def test_rest_preflight_is_inside_single_deadline_before_admission(service, monkeypatch):
    from dataclasses import replace

    instance, submissions, _, _ = service
    timeout = asyncio.timeout
    monkeypatch.setattr(asyncio, "timeout", lambda seconds: timeout(0.01))

    async def stalled(operation, request):
        await asyncio.Event().wait()

    context = replace(CONTEXT, preflight=stalled)
    with pytest.raises(ImageSearchError) as error:
        await instance.search("sources", inline(), context)
    assert error.value.reason_code == "deadline_exceeded"
    assert submissions == []


async def test_role_revocation_during_admission_denies_before_acquisition(service, monkeypatch):
    instance, submissions, config, _ = service
    config.allowed_user_ids.clear()
    config.allowed_roles = ["researcher"]
    calls = []

    async def roles(user_id):
        calls.append(user_id)
        return frozenset({"researcher"}) if len(calls) == 1 else frozenset()

    instance.roles_for_user = roles
    with pytest.raises(ImageSearchError) as error:
        await instance.search("sources", inline(), CONTEXT)
    assert error.value.reason_code == "backend_not_found"
    assert len(calls) == 2 and submissions == []


async def test_backends_timeout_and_pre_admission_auth_errors_translate_cleanly(service, monkeypatch):
    instance, submissions, _, _ = service
    timeout = asyncio.timeout
    monkeypatch.setattr(asyncio, "timeout", lambda seconds: timeout(0.01))

    async def slow_roles(_user_id):
        await asyncio.Event().wait()

    instance.roles_for_user = slow_roles
    with pytest.raises(ImageSearchError) as error:
        await instance.backends(CONTEXT)
    assert error.value.reason_code == "deadline_exceeded"

    monkeypatch.setattr(asyncio, "timeout", timeout)

    async def bad_user_id(_user_id):
        raise ValueError("non-numeric user id")

    instance.roles_for_user = bad_user_id
    with pytest.raises(ImageSearchError) as error:
        await instance.search("sources", inline(), CONTEXT)
    assert error.value.reason_code == "permission_denied"

    async def auth_db_down(_user_id):
        raise RuntimeError("auth db unavailable")

    instance.roles_for_user = auth_db_down
    with pytest.raises(ImageSearchError) as error:
        await instance.search("sources", inline(), CONTEXT)
    assert error.value.reason_code == "backend_unavailable"
    with pytest.raises(ImageSearchError) as error:
        await instance.backends(CONTEXT)
    assert error.value.reason_code == "backend_unavailable"
    assert submissions == []
