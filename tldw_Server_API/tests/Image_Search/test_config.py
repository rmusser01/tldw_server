"""Policy preflight must deny before the caller can acquire image bytes."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from tldw_Server_API.app.core.Image_Search import config as backend_policy
from tldw_Server_API.app.core.Image_Search.config import select_backend
from tldw_Server_API.app.core.Image_Search.contracts import (
    BackendCapabilities,
    BackendConfig,
    BackendInventory,
    ImageLimits,
    ImageSearchError,
    ImageSearchRequest,
    SearchContext,
)


async def allow_url(url):
    return "allow"


CONTEXT = SearchContext("u1", frozenset({"researcher"}), "request", allow_url)


def setup_backend(*, provider="custom_http", methods=("image_url", "image_base64"), max_results=25, **overrides):
    limits = {
        key: {"mime_types": ["image/png", "image/jpeg"], "max_image_bytes": 9000000, "max_image_pixels": 20000000}
        for key in methods
    }
    options = {operation: {"query": True, "language": True} for operation in ["sources", "similar", "identify"]}
    facts = BackendCapabilities.model_validate(
        {
            "schema_version": 1,
            "operations": ["sources", "similar", "identify"],
            "max_results": max_results,
            "input_limits": limits,
            "options": options,
        }
    )
    config = BackendConfig.model_validate(
        {
            "provider": provider,
            "base_url": "https://search.example.com",
            "allowed_user_ids": ["u1"],
            "operations": ["sources", "similar", "identify"],
            "input_limits": limits,
            "options": options,
            "max_results": max_results,
            "allow_private_images": True,
            **overrides,
        }
    )
    return config, facts


def select(raw=None, operation="sources", mode="direct", available=True, service_limits=None, **config_overrides):
    config, facts = setup_backend(**config_overrides)
    return select_backend(
        operation,
        ImageSearchRequest.model_validate(raw or {"upload_id": 1}),
        CONTEXT,
        {"b": config},
        {operation: "b"},
        {"b": facts},
        mode,
        available,
        service_limits=service_limits,
    )


@pytest.mark.parametrize("raw,expected", [({"upload_id": 1}, 5), ({"upload_id": 1, "limit": 5}, 5)])
def test_omitted_limit_resolves_after_backend_selection(raw, expected):
    assert select(raw, max_results=5).limit == expected


def test_explicit_limit_above_backend_max_is_not_clamped():
    with pytest.raises(ImageSearchError, match="result limit") as error:
        select({"upload_id": 1, "limit": 10}, max_results=5)
    assert error.value.reason_code == "unsupported_option"


@pytest.mark.parametrize("config", [{"allowed_user_ids": []}, {"allowed_user_ids": ["other"]}])
def test_inaccessible_backend_is_indistinguishable_from_unknown(config):
    with pytest.raises(ImageSearchError) as error:
        select(**config)
    assert error.value.reason_code == "backend_not_found"


def test_role_grant_permits_access():
    assert select(allowed_user_ids=[], allowed_roles=["researcher"]).backend_id == "b"


@pytest.mark.parametrize(
    "provider,operation", [("serpapi_google_lens", "identify"), ("tineye", "similar"), ("tineye", "identify")]
)
def test_provider_facts_cannot_advertise_unsupported_operation(provider, operation):
    with pytest.raises(ImageSearchError) as error:
        select(provider=provider, operation=operation)
    assert error.value.reason_code == "unsupported_capability"


@pytest.mark.parametrize("mode", ["disabled", "direct"])
def test_local_url_only_backend_requires_publication_opt_in(mode):
    with pytest.raises(ImageSearchError) as error:
        select(mode=mode, methods=("image_url",), self_hosted=True, forwards_externally=False)
    assert error.value.reason_code == "private_submission_denied"


def test_staging_requires_infrastructure_after_policy():
    with pytest.raises(ImageSearchError) as error:
        select(mode="staged", methods=("image_url",), available=False)
    assert error.value.reason_code == "staging_unavailable"


def test_local_direct_private_bytes_do_not_require_external_permission():
    assert select(mode="disabled", self_hosted=True, forwards_externally=False).method == "direct"


@pytest.mark.parametrize("provider", ["serpapi_google_lens", "serpapi_bing_visual", "tineye"])
def test_bundled_provider_cannot_claim_local_private_trust(provider):
    with pytest.raises(ImageSearchError) as error:
        select(mode="disabled", provider=provider, self_hosted=True, forwards_externally=False)
    assert error.value.reason_code == "private_submission_denied"


def test_custom_private_gate_cannot_be_overridden_by_staging():
    with pytest.raises(ImageSearchError) as error:
        select(mode="staged", allow_private_images=False)
    assert error.value.reason_code == "private_submission_denied"


def test_public_source_prefers_url_without_private_permission():
    assert (
        select({"image_url": "https://example.com/a.png"}, mode="disabled", allow_private_images=False).method
        == "public_url"
    )


def test_public_source_uses_direct_when_url_unsupported():
    assert (
        select(
            {"image_url": "https://example.com/a.png"},
            methods=("image_base64",),
            mode="disabled",
            allow_private_images=False,
        ).method
        == "direct"
    )


def test_private_source_chooses_direct_even_when_staging_available():
    assert select(mode="staged").method == "direct"


def test_source_query_is_rejected_before_acquisition():
    with pytest.raises(ImageSearchError) as error:
        select({"upload_id": 1, "query": "lamp"})
    assert error.value.reason_code == "unsupported_option"


@given(st.integers(1, 9000000), st.integers(1, 20000000))
def test_service_limits_only_narrow_hard_ceilings(byte_limit, pixel_limit):
    selected = select(service_limits=ImageLimits(byte_limit, pixel_limit, frozenset({"image/png"}), 1234, 5678))
    assert selected.limits.max_bytes == min(byte_limit, 3 * 1024 * 1024)
    assert selected.limits.max_pixels == min(pixel_limit, 16000000)
    assert selected.limits.mime_types == frozenset({"image/png"})
    assert (selected.limits.max_width, selected.limits.max_height) == (1234, 5678)


@pytest.mark.parametrize(
    "update",
    [
        {"schema_version": True},
        {"schema_version": 2},
        {"max_results": True},
        {"input_limits": {}},
        {"input_limits": {"image_url": {"mime_types": ["image/gif"], "max_image_bytes": 2, "max_image_pixels": 2}}},
        {"input_limits": {"image_url": {"mime_types": ["image/png"], "max_image_bytes": True, "max_image_pixels": 2}}},
        {"allowed_user_ids": ["u1"]},
    ],
)
def test_capability_protocol_is_strict_provider_facts_only(update):
    _, facts = setup_backend()
    with pytest.raises(ValidationError):
        BackendCapabilities.model_validate({**facts.model_dump(), **update})


def test_private_collection_requires_scoped_credential_configuration():
    with pytest.raises(ValidationError):
        setup_backend(collection_scope={"kind": "private", "name": "shared"})


def test_grants_rechecked_with_cached_provider_facts():
    config, facts = setup_backend(allowed_user_ids=[])
    with pytest.raises(ImageSearchError) as error:
        select_backend(
            "sources",
            ImageSearchRequest(upload_id=1),
            CONTEXT,
            {"b": config},
            {"sources": "b"},
            {"b": facts},
            "direct",
            True,
        )
    assert error.value.reason_code == "backend_not_found"


@pytest.mark.parametrize(
    "defaults,backends,arguments,reason",
    [
        ({}, {}, {}, "backend_not_configured"),
        ({"sources": "missing"}, {}, {}, "backend_not_configured"),
        ({}, {}, {"backend": "missing"}, "backend_not_found"),
    ],
)
def test_missing_default_and_explicit_backend_are_distinct(defaults, backends, arguments, reason):
    with pytest.raises(ImageSearchError) as error:
        select_backend(
            "sources",
            ImageSearchRequest.model_validate({"upload_id": 1, **arguments}),
            CONTEXT,
            backends,
            defaults,
            {},
            "direct",
            True,
        )
    assert error.value.reason_code == reason


def test_capabilities_missing_is_backend_unavailable():
    config, _ = setup_backend()
    with pytest.raises(ImageSearchError) as error:
        select_backend(
            "sources", ImageSearchRequest(upload_id=1), CONTEXT, {"b": config}, {"sources": "b"}, {}, "direct", True
        )
    assert error.value.reason_code == "backend_unavailable"


@pytest.mark.parametrize("mode", ["disabled", "direct", "staged"])
@pytest.mark.parametrize("methods", [("image_base64",), ("image_url",)])
def test_inventory_intersects_submission_policy_without_network(mode, methods):
    configured, facts = setup_backend(methods=methods, self_hosted=True, forwards_externally=False, max_results=5)
    inventory = backend_policy.backend_inventory(CONTEXT, {"b": configured}, {"sources": "b"}, {"b": facts}, mode, True)
    entry = inventory[0]
    assert entry.default_limit == 5 and entry.max_results == 5
    expected = (
        {"direct": ["image_url", "upload_id", "image_base64"]}
        if methods == ("image_base64",)
        else {"public_url": ["image_url"]}
    )
    if methods == ("image_url",) and mode == "staged":
        expected["staged"] = ["upload_id", "image_base64"]
    assert {method: limits.input_types for method, limits in entry.submission_methods.items()} == expected
    assert entry.options["sources"].query is False
    serialized = entry.model_dump()
    assert set(serialized) == {
        "backend",
        "provider",
        "collection_scope",
        "operations",
        "options",
        "max_results",
        "default_limit",
        "default_operations",
        "submission_methods",
    }


def test_inventory_rechecks_grants_private_policy_and_facts():
    configured, facts = setup_backend(self_hosted=True, forwards_externally=False)

    def listing(cfg, snapshots):
        return backend_policy.backend_inventory(CONTEXT, {"b": cfg}, {"sources": "b"}, snapshots, "disabled", True)

    assert listing(configured, {"b": facts})[0].submission_methods["direct"].input_types == [
        "upload_id",
        "image_base64",
    ]
    configured.allowed_user_ids = []
    assert listing(configured, {"b": facts}) == []
    configured.allowed_roles = ["researcher"]
    configured.allow_private_images = False
    assert listing(configured, {"b": facts})[0].submission_methods.keys() == {"public_url"}
    assert listing(configured, {}) == []


def test_inventory_forwarding_proxy_remains_external():
    configured, facts = setup_backend(methods=("image_base64",), self_hosted=True, forwards_externally=True)
    entry = backend_policy.backend_inventory(CONTEXT, {"b": configured}, {}, {"b": facts}, "disabled", False)[0]
    assert entry.submission_methods["direct"].input_types == ["image_url"]


def test_policy_intersects_provider_and_local_method_caps():
    config, facts = setup_backend()
    direct = {
        "mime_types": ["image/png", "image/webp"],
        "max_image_bytes": 400000,
        "max_image_pixels": 10000,
        "max_width": 500,
    }
    url = {"mime_types": ["image/png"], "max_image_bytes": 2500000, "max_image_pixels": 100000, "max_height": 600}
    config = BackendConfig.model_validate(
        {**config.model_dump(), "input_limits": {"image_url": url, "image_base64": direct}}
    )
    selection = select_backend(
        "sources",
        ImageSearchRequest(upload_id=1),
        CONTEXT,
        {"b": config},
        {"sources": "b"},
        {"b": facts},
        "staged",
        True,
    )
    assert selection.method == "direct"
    assert selection.limits == ImageLimits(400000, 10000, frozenset({"image/png"}), 500)


@given(st.integers(1, 100), st.integers(1, 100))
def test_configured_result_max_cannot_expand_provider_max(configured_max, provider_max):
    config, facts = setup_backend(max_results=provider_max)
    config = BackendConfig.model_validate({**config.model_dump(), "max_results": configured_max})
    selected = select_backend(
        "sources",
        ImageSearchRequest(upload_id=1),
        CONTEXT,
        {"b": config},
        {"sources": "b"},
        {"b": facts},
        "direct",
        True,
    )
    assert selected.limit == min(10, configured_max, provider_max)


@pytest.mark.parametrize("option", ["query", "language"])
def test_option_requires_both_provider_and_configuration(option):
    with pytest.raises(ImageSearchError) as error:
        select({"upload_id": 1, option: "en"}, operation="similar", options={})
    assert error.value.reason_code == "unsupported_option"


def test_no_mime_intersection_is_rejected_without_method_fallback():
    with pytest.raises(ImageSearchError) as error:
        select(service_limits=ImageLimits(1000, 1000, frozenset({"image/webp"})), mode="staged")
    assert error.value.reason_code == "unsupported_image"


@pytest.mark.parametrize(
    "provider,operations", [("serpapi_google_lens", ["identify"]), ("tineye", ["similar"]), ("tineye", ["identify"])]
)
def test_inventory_cannot_advertise_unsubstantiated_operations(provider, operations):
    with pytest.raises(ValidationError):
        BackendInventory.model_validate(
            {
                "backend": "b",
                "provider": provider,
                "collection_scope": {"kind": "web"},
                "operations": operations,
                "options": {},
                "max_results": 25,
                "default_limit": 10,
                "submission_methods": {},
            }
        )


def test_inventory_default_limit_must_match_effective_maximum():
    with pytest.raises(ValidationError):
        BackendInventory.model_validate(
            {
                "backend": "b",
                "provider": "custom_http",
                "collection_scope": {"kind": "web"},
                "operations": ["sources"],
                "options": {},
                "max_results": 5,
                "default_limit": 10,
                "submission_methods": {},
            }
        )
