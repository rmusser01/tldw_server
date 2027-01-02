def test_fingerprint_prefers_doi_over_url_and_title():
    from tldw_Server_API.app.core.Research.discovery.identity import build_fingerprint

    first = build_fingerprint({"doi": "10.1000/Example", "url": "https://a.test/paper", "title": "A"})
    second = build_fingerprint({"doi": "https://doi.org/10.1000/example", "url": "https://b.test/other", "title": "B"})

    assert first == second
    assert first.startswith("doi:")


def test_canonicalize_url_allows_safe_filenames_with_sensitive_word_substrings():
    from tldw_Server_API.app.core.Research.discovery.identity import canonicalize_url

    assert (
        canonicalize_url("https://repo.example/files/tokenization-paper.pdf")
        == "https://repo.example/files/tokenization-paper.pdf"
    )
    assert (
        canonicalize_url("https://repo.example/files/secret-sharing.pdf")
        == "https://repo.example/files/secret-sharing.pdf"
    )


def test_merge_records_preserves_all_provenance_and_primary_source():
    from tldw_Server_API.app.core.Research.discovery.identity import normalize_and_merge_records

    results = normalize_and_merge_records(
        [
            {
                "source_id": "openalex",
                "provider": "openalex",
                "doi": "10.1000/example",
                "title": "Paper",
            },
            {
                "source_id": "crossref",
                "provider": "crossref",
                "doi": "10.1000/example",
                "title": "Paper",
            },
        ],
        catalog_version="research-discovery-v1",
    )

    assert len(results) == 1
    assert results[0].primary_source_id == "openalex"
    assert {item.source_id for item in results[0].merged_provenance} == {
        "openalex",
        "crossref",
    }


def test_catalog_order_and_provider_rank_are_independent_across_input_orders():
    from tldw_Server_API.app.core.Research.discovery.identity import normalize_and_merge_records, stable_result_id

    openalex = {"source_id": "openalex", "title": "Primary", "doi": "10.1000/shared", "source_rank": "42"}
    crossref = {"source_id": "crossref", "title": "Secondary with a longer title", "doi": "10.1000/shared", "rank": 1}
    unranked = {"source_id": "openalex", "title": "Other", "doi": "10.1000/other"}
    local = {"source_id": "local", "title": "Local", "doi": "10.1000/local", "source_priority": 0}
    records = [crossref, unranked, local, openalex]
    forward = normalize_and_merge_records(records, "test-catalog")
    assert forward == normalize_and_merge_records(records[::-1], "test-catalog")  # nosec B101
    assert forward[0].primary_source_id == "local"  # nosec B101
    merged = next(item for item in forward if item.doi == "10.1000/shared")
    assert merged.result_id == stable_result_id(merged.fingerprint, "openalex", "openalex")  # nosec B101
    assert merged.ranking_signals["primary_source_priority"] == 10  # nosec B101
    assert [(p.source_id, p.source_rank) for p in merged.merged_provenance] == [  # nosec B101
        ("openalex", 42), ("crossref", 1)
    ]
    assert next(r for r in forward if r.doi == "10.1000/other").merged_provenance[0].source_rank is None  # nosec B101


def test_provider_rank_accepts_nonnegative_positions_and_ignores_invalid_values():
    from tldw_Server_API.app.core.Research.discovery.identity import normalize_and_merge_records

    def rank(**metadata):
        result, = normalize_and_merge_records([{"source_id": "openalex", "title": "Study", **metadata}], "test")
        assert result.ranking_signals["primary_source_priority"] == 10  # nosec B101
        return result.merged_provenance[0].source_rank

    assert rank(source_rank=0, rank=9) == 0  # nosec B101
    assert rank(source_rank="bad", rank="02") == 2  # nosec B101
    for invalid in (True, -1, 1.5, "²"):
        assert rank(source_rank=invalid) is None  # nosec B101


def test_provider_rank_stays_out_of_merged_result_metadata():
    from tldw_Server_API.app.core.Research.discovery.identity import normalize_and_merge_records

    result, = normalize_and_merge_records(
        [
            {"source_id": "openalex", "doi": "10.1000/paper", "source_rank": 4, "category": "research"},
            {"source_id": "crossref", "doi": "10.1000/paper", "rank": 1},
        ],
        "test",
    )
    assert not {"source_rank", "rank"}.intersection(result.safe_metadata)  # nosec B101
    assert result.safe_metadata["category"] == "research"  # nosec B101
    assert [p.source_rank for p in result.merged_provenance] == [4, 1]  # nosec B101


def test_normalized_result_assigns_contiguous_candidate_ranks_after_deduplication():
    from tldw_Server_API.app.core.Research.discovery.identity import normalize_and_merge_records

    base = {"doi": "10.1000/shared", "title": "Shared"}
    preferred = {**base, "source_id": "openalex", "pdf_url": "https://openalex.example/study.pdf"}
    secondary = {**base, "source_id": "crossref", "pdf_url": "https://crossref.example/study.pdf"}
    normalized, = normalize_and_merge_records([preferred, secondary, preferred.copy()], "test-catalog")
    replay, = normalize_and_merge_records([secondary, preferred, preferred.copy()], "test-catalog")
    candidates = normalized.oa_candidates
    assert candidates == replay.oa_candidates  # nosec B101
    assert len({item.candidate_id for item in candidates}) == 2  # nosec B101
    assert [item.rank for item in candidates] == [1, 2]  # nosec B101
    assert normalized.recommended_candidate_id == candidates[0].candidate_id  # nosec B101


def test_safe_provider_metadata_drops_raw_url_containers():
    from tldw_Server_API.app.core.Research.discovery.identity import safe_provider_metadata

    metadata = safe_provider_metadata(
        {
            "title": "Paper",
            "raw_urls": ["https://repo.example/paper.pdf?token=SECRET"],
            "url": "https://repo.example/paper.pdf?X-Amz-Signature=SECRET",
            "links": [{"url": "https://repo.example/other.pdf?token=SECRET"}],
        }
    )

    assert metadata == {"title": "Paper"}


def test_safe_provider_metadata_drops_reviewer_sensitive_key_probe():
    from tldw_Server_API.app.core.Research.discovery.identity import safe_provider_metadata

    metadata = safe_provider_metadata(
        {
            "access_token": "SECRET",
            "api-key": "SECRET",
            "header": "Bearer SECRET",
            "file": "raw.pdf",
            "link": "https://x.test?token=SECRET",
            "safe": "ok",
        }
    )

    assert metadata == {"safe": "ok"}


def test_safe_provider_metadata_drops_common_sensitive_key_separators():
    from tldw_Server_API.app.core.Research.discovery.identity import safe_provider_metadata

    metadata = safe_provider_metadata(
        {
            "download-url": "https://x.test/paper.pdf?token=SECRET",
            "pdf url": "https://x.test/paper.pdf?token=SECRET",
            "apiKey": "SECRET",
            "raw-files": ["paper.pdf"],
            "safe_field": "ok",
        }
    )

    assert metadata == {"safe_field": "ok"}


def test_safe_provider_metadata_drops_url_like_values_with_sensitive_material():
    from tldw_Server_API.app.core.Research.discovery.identity import safe_provider_metadata

    metadata = safe_provider_metadata(
        {
            "href": "https://repo.example/paper.pdf?token=SECRET",
            "uri": "https://repo.example/paper.pdf#SECRET",
            "openAccessPdf": {
                "href": "https://repo.example/other.pdf?authToken=SECRET",
                "label": "repository copy",
            },
            "safe": "ok",
        }
    )

    assert metadata == {"openAccessPdf": {"label": "repository copy"}, "safe": "ok"}


def test_safe_provider_metadata_drops_encoded_query_material_in_url_paths():
    from tldw_Server_API.app.core.Research.discovery.identity import safe_provider_metadata

    metadata = safe_provider_metadata(
        {
            "href": "https://repo.example/files/paper.pdf%3Ftoken%3DSECRET",
            "safe": "ok",
        }
    )

    assert metadata == {"safe": "ok"}


def test_normalize_and_merge_records_drops_unsafe_urls_from_safe_metadata_and_provenance():
    from tldw_Server_API.app.core.Research.discovery.identity import normalize_and_merge_records

    results = normalize_and_merge_records(
        [
            {
                "source_id": "openalex",
                "provider": "openalex",
                "doi": "10.1000/example",
                "title": "Paper",
                "href": "https://repo.example/paper.pdf?token=SECRET",
                "best_oa_location": {
                    "href": "https://repo.example/best.pdf?authToken=SECRET",
                    "host_type": "repository",
                },
            }
        ],
        catalog_version="research-discovery-v1",
    )

    result = results[0]
    assert "href" not in result.safe_metadata
    assert result.safe_metadata["best_oa_location"] == {"host_type": "repository"}
    assert "href" not in result.merged_provenance[0].safe_metadata
    assert result.merged_provenance[0].safe_metadata["best_oa_location"] == {"host_type": "repository"}
    assert "SECRET" not in str(result.safe_metadata)
    assert "SECRET" not in str(result.merged_provenance[0].safe_metadata)


def test_normalize_and_merge_records_drops_encoded_token_url_identity_material():
    from tldw_Server_API.app.core.Research.discovery.identity import normalize_and_merge_records

    encoded_url = "https://repo.example/files/paper.pdf%3Ftoken%3DSECRET"
    results = normalize_and_merge_records(
        [
            {
                "source_id": "openalex",
                "provider": "openalex",
                "title": "Paper",
                "url": encoded_url,
                "href": encoded_url,
            }
        ],
        catalog_version="research-discovery-v1",
    )

    result = results[0]
    assert result.canonical_url is None
    assert result.fingerprint.startswith("title:")
    assert "SECRET" not in result.fingerprint
    assert "%3Ftoken" not in result.fingerprint
    assert "SECRET" not in str(result.safe_metadata)
    assert "SECRET" not in str(result.merged_provenance[0].safe_metadata)


def test_normalize_and_merge_records_drops_unsafe_provider_id_values():
    from tldw_Server_API.app.core.Research.discovery.identity import normalize_and_merge_records

    results = normalize_and_merge_records(
        [
            {
                "source_id": "openalex",
                "provider": "openalex",
                "doi": "10.1000/example",
                "title": "Paper",
                "provider_ids": {
                    "safe": "openalex:W123",
                    "opaque": "https://repo.example/paper.pdf?token=SECRET",
                },
            }
        ],
        catalog_version="research-discovery-v1",
    )

    result = results[0]
    assert result.provider_ids == {"doi": "10.1000/example", "safe": "openalex:W123"}
    assert result.merged_provenance[0].provider_ids == {
        "doi": "10.1000/example",
        "safe": "openalex:W123",
    }
    assert "SECRET" not in str(result.provider_ids)
    assert "token=SECRET" not in str(result)


def test_signed_oa_url_is_redacted_from_response_snapshot_and_candidate_id():
    from tldw_Server_API.app.core.Research.discovery.oa import build_oa_candidates

    raw_url = "https://repo.example/files/paper.pdf?X-Amz-Signature=SECRET&Expires=999"
    candidates = build_oa_candidates(
        result_fingerprint="doi:10.1000/example",
        source_id="openalex",
        provider="openalex",
        doi="10.1000/example",
        raw_urls=[raw_url],
    )

    candidate = candidates[0]
    assert candidate.url_redacted is True
    assert candidate.safe_url == "https://repo.example/files/paper.pdf"
    assert "SECRET" not in candidate.candidate_id
    assert "X-Amz-Signature" not in candidate.candidate_id
    assert candidate.resolver_reference is not None
    assert candidate.requires_reresolution is True


def test_oa_candidate_url_strips_userinfo_and_all_query_strings():
    from tldw_Server_API.app.core.Research.discovery.oa import build_oa_candidates

    candidates = build_oa_candidates(
        result_fingerprint="doi:10.1000/example",
        source_id="openalex",
        provider="openalex",
        doi="10.1000/example",
        raw_urls=["https://user:pass@repo.example:8443/files/paper.pdf?download=1"],
    )

    candidate = candidates[0]
    assert candidate.url_redacted is True
    assert candidate.safe_url == "https://repo.example:8443/files/paper.pdf"
    assert candidate.requires_reresolution is True
    assert "user" not in candidate.candidate_id
    assert "pass" not in candidate.candidate_id
    assert "download=1" not in candidate.candidate_id


def test_oa_candidate_url_strips_unknown_tokenish_query_names():
    from tldw_Server_API.app.core.Research.discovery.oa import build_oa_candidates

    candidates = build_oa_candidates(
        result_fingerprint="doi:10.1000/example",
        source_id="openalex",
        provider="openalex",
        doi="10.1000/example",
        raw_urls=["https://repo.example/files/paper.pdf?authToken=SECRET"],
    )

    candidate = candidates[0]
    assert candidate.url_redacted is True
    assert candidate.safe_url == "https://repo.example/files/paper.pdf"
    assert "authToken" not in candidate.candidate_id
    assert "SECRET" not in candidate.candidate_id


def test_oa_candidate_allows_safe_filename_with_sensitive_word_substring():
    from tldw_Server_API.app.core.Research.discovery.oa import build_oa_candidates

    candidates = build_oa_candidates(
        result_fingerprint="doi:10.1000/example",
        source_id="openalex",
        provider="openalex",
        doi="10.1000/example",
        raw_urls=["https://repo.example/files/tokenization-paper.pdf"],
    )

    candidate = candidates[0]
    assert candidate.safe_url == "https://repo.example/files/tokenization-paper.pdf"
    assert candidate.url_redacted is False


def test_oa_candidate_drops_encoded_query_material_in_path():
    from tldw_Server_API.app.core.Research.discovery.oa import build_oa_candidates

    candidates = build_oa_candidates(
        result_fingerprint="doi:10.1000/example",
        source_id="openalex",
        provider="openalex",
        doi="10.1000/example",
        raw_urls=["https://repo.example/files/paper.pdf%3Ftoken%3DSECRET"],
    )

    assert candidates == []


def test_oa_candidate_drops_path_param_token_material():
    from tldw_Server_API.app.core.Research.discovery.oa import build_oa_candidates

    candidates = build_oa_candidates(
        result_fingerprint="doi:10.1000/example",
        source_id="openalex",
        provider="openalex",
        doi="10.1000/example",
        raw_urls=["https://repo.example/files/paper.pdf;token=SECRET"],
    )

    assert candidates == []


def test_oa_candidate_drops_url_with_invalid_port():
    from tldw_Server_API.app.core.Research.discovery.oa import sanitize_candidate_url

    safe_url, redacted = sanitize_candidate_url("https://repo.example:bad/files/paper.pdf")

    assert safe_url is None
    assert redacted is False


def test_metadata_url_with_invalid_percent_encoded_userinfo_is_unsafe():
    from tldw_Server_API.app.core.Research.discovery.identity import safe_provider_metadata

    cleaned = safe_provider_metadata({"landing_page": "https://%gg@example.com/paper"})

    assert cleaned == {}


def test_oa_candidate_ids_ignore_unsafe_provider_ids_without_doi():
    from tldw_Server_API.app.core.Research.discovery.oa import build_oa_candidates

    base_candidates = build_oa_candidates(
        result_fingerprint="provider:openalex:id:abc",
        source_id="openalex",
        provider="openalex",
        doi=None,
        provider_ids={"safe": "openalex:W123"},
        raw_urls=["https://repo.example/files/paper.pdf"],
    )
    unsafe_candidates = build_oa_candidates(
        result_fingerprint="provider:openalex:id:abc",
        source_id="openalex",
        provider="openalex",
        doi=None,
        provider_ids={
            "safe": "openalex:W123",
            "opaque": "https://repo.example/paper.pdf?token=SECRET",
        },
        raw_urls=["https://repo.example/files/paper.pdf"],
    )

    assert unsafe_candidates[0].resolver_reference == base_candidates[0].resolver_reference
    assert unsafe_candidates[0].candidate_id == base_candidates[0].candidate_id
    assert "SECRET" not in unsafe_candidates[0].resolver_reference
    assert "SECRET" not in unsafe_candidates[0].candidate_id


def test_unpaywall_resolver_wraps_doi_lookup_and_sanitizes_signed_pdf_url():
    from tldw_Server_API.app.core.Research.discovery.oa import ResearchOAResolver

    calls = []

    def fake_resolve_oa_pdf(doi):
        calls.append(doi)
        return "https://repo.example/paper.pdf?token=SECRET", None

    resolver = ResearchOAResolver(resolve_oa_pdf_fn=fake_resolve_oa_pdf)
    candidates = resolver.resolve_for_result(
        result_fingerprint="doi:10.1000/example",
        source_id="unpaywall",
        provider="unpaywall",
        doi="10.1000/example",
        provider_ids={"doi": "10.1000/example"},
        raw_urls=[],
    )

    assert calls == ["10.1000/example"]
    assert candidates[0].url_redacted is True
    assert candidates[0].safe_url == "https://repo.example/paper.pdf"
    assert "SECRET" not in candidates[0].candidate_id


def test_discovery_result_recommends_first_stable_pdf_candidate():
    from tldw_Server_API.app.core.Research.discovery.identity import normalize_and_merge_records

    results = normalize_and_merge_records(
        [
            {
                "source_id": "openalex",
                "provider": "openalex",
                "title": "Stable candidate selection",
                "doi": "10.1000/stable-selection",
                "raw_urls": [
                    "https://repo.example/signed.pdf?token=SECRET",
                    "https://repo.example/stable.pdf",
                ],
            }
        ],
        catalog_version="research-discovery-v1",
    )

    result = results[0]
    stable_candidate = next(candidate for candidate in result.oa_candidates if not candidate.requires_reresolution)
    assert result.recommended_candidate_id == stable_candidate.candidate_id
    assert result.ingest_eligible is True


def test_discovery_result_marks_redacted_only_pdf_as_ineligible():
    from tldw_Server_API.app.core.Research.discovery.identity import normalize_and_merge_records

    results = normalize_and_merge_records(
        [
            {
                "source_id": "openalex",
                "provider": "openalex",
                "title": "Signed candidate only",
                "doi": "10.1000/signed-only",
                "pdf_url": "https://repo.example/signed-only.pdf?token=SECRET",
            }
        ],
        catalog_version="research-discovery-v1",
    )

    result = results[0]
    assert result.recommended_candidate_id is None
    assert result.ingest_eligible is False


def test_phase2a_candidate_helper_accepts_only_stable_pdf():
    from tldw_Server_API.app.core.Research.discovery.models import (
        DiscoveryOACandidate,
        is_phase2a_media_handoff_candidate,
    )

    def candidate(candidate_type="pdf", safe_url="https://repo.example/paper.pdf", **overrides):
        values = {
            "candidate_id": "candidate-1",
            "candidate_type": candidate_type,
            "safe_url": safe_url,
            "resolver_reference": None,
            "url_redacted": False,
            "requires_reresolution": False,
            "provider": "test",
            "access_status": "open",
            "license_hint": None,
            "content_type_hint": "application/pdf",
            "rank": 1,
            "confidence": 1.0,
            "warnings": (),
        }
        values.update(overrides)
        return DiscoveryOACandidate(**values)

    assert is_phase2a_media_handoff_candidate(candidate()) is True
    assert is_phase2a_media_handoff_candidate(candidate("html_full_text")) is False
    assert is_phase2a_media_handoff_candidate(candidate("landing_page")) is False
    assert is_phase2a_media_handoff_candidate(candidate("repository_file")) is False
    assert is_phase2a_media_handoff_candidate(candidate("metadata_only")) is False
    assert is_phase2a_media_handoff_candidate(candidate(safe_url=None)) is False
    assert is_phase2a_media_handoff_candidate(candidate(url_redacted=True)) is False
    assert is_phase2a_media_handoff_candidate(candidate(requires_reresolution=True)) is False


def test_malformed_authority_is_omitted_from_identity_metadata_and_candidates():
    from tldw_Server_API.app.core.Research.discovery.identity import (
        canonicalize_url,
        has_unsafe_url_path_material,
        safe_provider_metadata,
    )
    from tldw_Server_API.app.core.Research.discovery.oa import sanitize_candidate_url

    for raw in ("https://[broken/paper", "https://invalid:bad/paper", "https://host／other/paper"):
        assert canonicalize_url(raw) is None
        assert has_unsafe_url_path_material(raw)
        assert safe_provider_metadata({"href": raw, "name": "kept"}) == {"name": "kept"}
        assert sanitize_candidate_url(raw) == (None, False)

    for prose in ("HTTP: The Definitive Guide", "HTTPS: Transport Security"):
        assert canonicalize_url(prose) is None
        assert not has_unsafe_url_path_material(prose)
        assert safe_provider_metadata({"title": prose}) == {"title": prose}
        assert sanitize_candidate_url(prose) == (None, False)


def test_ipv6_authority_preserves_brackets_and_display_port():
    from tldw_Server_API.app.core.Research.discovery.identity import canonicalize_url
    from tldw_Server_API.app.core.Research.discovery.oa import sanitize_candidate_url

    for scheme, display_port, canonical_port in [
        ("https", "", ""),
        ("https", ":443", ""),
        ("http", ":80", ""),
        ("https", ":8843", ":8843"),
    ]:
        base = f"{scheme}://[2001:db8::1]"
        raw = f"{base}{display_port}/a%62?token=SECRET"
        assert canonicalize_url(raw) == f"{base}{canonical_port}/ab"
        assert sanitize_candidate_url(raw) == (f"{base}{display_port}/a%62", True)
