"""Normalize only typed evidence-backed bounded result fields."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from tldw_Server_API.app.core.Image_Search.contracts import (
    BackendSelection,
    CollectionScope,
    ImageLimits,
    ImageSearchError,
    ImageSearchResult,
    Score,
    normalize_result,
)


def normalize(results, operation="sources", **payload):
    selection = BackendSelection(
        "b", "custom_http", operation, "direct", ImageLimits(100, 100, frozenset({"image/png"})), 25
    )
    return normalize_result(
        operation,
        {"results": results, "truncated": False, "warnings": [], **payload},
        selection=selection,
        collection=CollectionScope(kind="web"),
    )


def source(title="a", **fields):
    return {"title": title, "page_url": "https://example.com/page", **fields}


def test_preserves_order_score_scale_and_precision():
    private_marker = "provider-only metadata"
    result = normalize(
        [
            source("b", score={"value": 0.78, "scale": "provider distance"}, first_seen_at="2020-01"),
            source("a", first_seen_at="2020-01-02T10:20:30+03:00", raw_secret=private_marker),
        ]
    )
    assert [entry.title for entry in result.results] == ["b", "a"]
    assert result.results[0].score.model_dump() == {"value": 0.78, "scale": "provider distance"}
    assert result.results[0].first_seen_raw == "2020-01"
    assert result.results[0].first_seen_at is None
    assert result.results[1].first_seen_at == "2020-01-02T10:20:30+03:00"
    assert "raw_secret" not in result.model_dump_json()
    assert private_marker not in result.model_dump_json()


def test_empty_provider_results_are_success():
    assert normalize([]).result_count == 0


def test_public_url_normalization_is_idempotent_at_warning_capacity():
    selection = BackendSelection(
        "b", "custom_http", "sources", "public_url", ImageLimits(100, 100, frozenset({"image/png"})), 25
    )
    first = normalize_result(
        "sources",
        {"results": [source()], "warnings": [{"code": f"note_{i}", "message": "note"} for i in range(19)]},
        selection=selection,
        collection=CollectionScope(kind="web"),
    )
    final = normalize_result("sources", first.model_dump(), selection=selection, collection=CollectionScope(kind="web"))
    assert final.model_dump() == first.model_dump()
    assert [warning.code for warning in final.warnings].count("provider_refetches_url") == 1


def test_required_evidence_warning_survives_public_url_renormalization():
    selection = BackendSelection(
        "b", "custom_http", "identify", "public_url", ImageLimits(100, 100, frozenset({"image/png"})), 25
    )
    result = normalize_result(
        "identify",
        {
            "results": [],
            "warnings": [{"code": f"note_{i}", "message": "note"} for i in range(19)]
            + [{"code": "insufficient_identification_evidence", "message": "No evidence"}],
        },
        selection=selection,
        collection=CollectionScope(kind="web"),
    )
    assert "insufficient_identification_evidence" in [warning.code for warning in result.warnings]
    assert len(result.warnings) == 20 and result.truncated


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"results": None},
        {"results": {}},
        {"results": [], "truncated": "false"},
        {"results": [], "ok": False},
        {"results": [], "schema_version": True},
    ],
)
def test_invalid_top_level_is_domain_failure(payload):
    selection = BackendSelection(
        "b", "custom_http", "sources", "direct", ImageLimits(100, 100, frozenset({"image/png"})), 25
    )
    with pytest.raises(ImageSearchError) as error:
        normalize_result("sources", payload, selection=selection, collection=CollectionScope(kind="web"))
    assert error.value.reason_code == "provider_response_invalid"


def test_all_malformed_nonempty_is_not_empty_success():
    with pytest.raises(ImageSearchError) as error:
        normalize([{"title": "missing link"}, source(width=True)])
    assert error.value.reason_code == "provider_response_invalid"


def test_malformed_entries_are_dropped_without_reordering_valid_ones():
    result = normalize([source("first"), {"title": "bad"}, source("last")])
    assert [entry.title for entry in result.results] == ["first", "last"]
    assert result.truncated


def test_visual_titles_are_not_identifications():
    result = normalize([{"title": "Famous lamp", "page_url": "https://example.com"}], "identify")
    assert result.results == []
    assert "insufficient_identification_evidence" in [warning.code for warning in result.warnings]


def test_identification_requires_evidence_and_caps_links():
    result = normalize(
        [{"name": "Lamp", "entity_type": "product", "evidence": [source(str(index)) for index in range(8)]}], "identify"
    )
    assert len(result.results[0].evidence) == 5
    assert result.truncated


def test_text_clips_but_oversized_links_drop_whole_entry():
    result = normalize([source("x" * 501), source("omit", page_url="https://example.com/" + "x" * 8192)])
    assert len(result.results[0].title) == 500
    assert result.result_count == 1
    assert result.truncated


def test_output_byte_bound_drops_whole_entries():
    result = normalize(
        [
            source(
                str(index),
                page_url="https://example.com/" + "é" * 8000,
                image_url="https://example.com/" + "é" * 8000,
                thumbnail_url="https://example.com/" + "é" * 8000,
            )
            for index in range(25)
        ]
    )
    assert len(result.model_dump_json(exclude_none=True).encode()) <= 256 * 1024
    assert 0 < result.result_count < 25
    assert result.truncated


def test_warning_count_and_descriptions_are_bounded():
    result = normalize([], warnings=[{"code": "provider_note", "message": "x" * 3000} for _ in range(25)])
    assert len(result.warnings) <= 20
    assert all(len(warning.message) <= 2000 for warning in result.warnings)
    assert result.truncated


@given(st.floats(allow_nan=False, allow_infinity=False))
def test_finite_scores_preserve_provider_semantics(value):
    assert Score(value=value, scale="distance").value == value


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), True, "0.5"])
def test_nonfinite_or_coerced_scores_rejected(value):
    with pytest.raises(ValidationError):
        Score(value=value, scale="distance")


def test_envelope_rejects_mixed_operation_variants():
    result = normalize([source()]).model_dump()
    result["results"] = [{"name": "Lamp", "entity_type": "object", "evidence": [source()]}]
    with pytest.raises(ValidationError):
        ImageSearchResult.model_validate(result)


@given(st.lists(st.text(min_size=1, max_size=900), max_size=40))
def test_normalization_count_and_text_bounds(titles):
    result = normalize([source(title) for title in titles])
    assert result.result_count <= 25
    assert all(len(entry.title) <= 500 for entry in result.results)


@pytest.mark.parametrize(
    "entry",
    [{}, {"name": 123, "entity_type": "object"}, {"name": "Lamp", "entity_type": "nonsense"}, {"title": "Lamp"}],
)
def test_malformed_candidate_is_not_insufficient_evidence_success(entry):
    with pytest.raises(ImageSearchError) as error:
        normalize([entry], "identify")
    assert error.value.reason_code == "provider_response_invalid"


def test_valid_named_candidate_without_evidence_is_empty_success():
    result = normalize([{"name": "Lamp", "entity_type": "product"}], "identify")
    assert result.result_count == 0
    assert result.warnings[0].code == "insufficient_identification_evidence"


def test_missing_optional_values_are_omitted_in_default_serialization():
    result = normalize([source(score=None, image_url=None)])
    assert "score" not in result.model_dump()["results"][0]
    assert "image_url" not in result.model_dump()["results"][0]
    assert "name" not in result.model_dump()["collection_scope"]


def test_private_results_use_opaque_assets_only():
    selection = BackendSelection(
        "b", "custom_http", "sources", "direct", ImageLimits(100, 100, frozenset({"image/png"})), 25
    )
    result = normalize_result(
        "sources",
        {"results": [{"title": "Asset", "asset_id": "id-123"}, {"title": "Path", "asset_id": "/secret/file"}]},
        selection=selection,
        collection=CollectionScope(kind="private", name="Shared collection"),
    )
    assert result.result_count == 1
    assert result.results[0].asset_id == "id-123"


def test_asset_in_web_collection_is_malformed():
    with pytest.raises(ImageSearchError):
        normalize([{"title": "Asset", "asset_id": "id-123"}])


def test_valid_product_metadata_remains_provider_text():
    result = normalize(
        [
            source(
                product={
                    "name": "Lamp",
                    "price": "$14.99",
                    "currency": "USD",
                    "availability": "in stock",
                    "tracking": "drop",
                }
            )
        ],
        "similar",
    )
    assert result.results[0].product.model_dump() == {
        "name": "Lamp",
        "price": "$14.99",
        "currency": "USD",
        "availability": "in stock",
    }


def test_partial_identification_evidence_is_dropped():
    result = normalize(
        [
            {
                "name": "Lamp",
                "entity_type": "product",
                "evidence": [{"title": "bad"}, source("support")],
                "confidence": {"value": 97, "scale": "provider confidence"},
            }
        ],
        "identify",
    )
    assert result.results[0].evidence[0].title == "support"
    assert result.results[0].confidence.value == 97


def test_all_malformed_evidence_is_provider_failure():
    with pytest.raises(ImageSearchError):
        normalize([{"name": "Lamp", "entity_type": "object", "evidence": [{"title": "missing link"}]}], "identify")


@pytest.mark.parametrize("malformed", [[], [{"title": "missing link"}]])
def test_oversized_identification_evidence_is_bounded_empty_success(malformed):
    evidence = [source("support", page_url="https://example.com/" + "x" * 8192), *malformed]
    result = normalize([{"name": "Lamp", "entity_type": "object", "evidence": evidence}], "identify")
    assert result.result_count == 0
    assert result.truncated
    assert "identifier_oversized" in [warning.code for warning in result.warnings]


def test_oversized_url_does_not_hide_structurally_malformed_evidence():
    evidence = [{"page_url": "https://example.com/" + "x" * 8192}, {"title": "missing link"}]
    with pytest.raises(ImageSearchError) as error:
        normalize([{"name": "Lamp", "entity_type": "object", "evidence": evidence}], "identify")
    assert error.value.reason_code == "provider_response_invalid"


def test_all_oversized_links_can_be_omitted_without_cutting_identifiers():
    result = normalize([source(page_url="https://example.com/" + "x" * 8192)])
    assert result.result_count == 0
    assert result.truncated


@given(st.integers(1, 25), st.integers(0, 60))
def test_requested_result_bound(limit, count):
    selection = BackendSelection(
        "b", "custom_http", "sources", "public_url", ImageLimits(100, 100, frozenset({"image/png"})), limit
    )
    result = normalize_result(
        "sources",
        {"results": [source(str(index)) for index in range(count)]},
        selection=selection,
        collection=CollectionScope(kind="web"),
    )
    assert result.result_count == min(limit, count)
    assert "provider_refetches_url" in [warning.code for warning in result.warnings]
    assert result.truncated == (count > limit)


def test_unhashable_entity_type_is_a_safe_provider_error():
    with pytest.raises(ImageSearchError) as error:
        normalize([{"name": "Lamp", "entity_type": [], "evidence": []}], "identify")
    assert error.value.reason_code == "provider_response_invalid"


def test_unhashable_operation_is_a_validation_error():
    raw = normalize([]).model_dump()
    raw["operation"] = []
    with pytest.raises(ValidationError):
        ImageSearchResult.model_validate(raw)


def test_insufficient_evidence_notice_survives_provider_warning_bound():
    result = normalize(
        [{"name": "Lamp", "entity_type": "product"}],
        "identify",
        warnings=[{"code": "provider_note", "message": "note"} for _ in range(20)],
    )
    assert "insufficient_identification_evidence" in [warning.code for warning in result.warnings]
    assert len(result.warnings) == 20
