import pytest

from tldw_Server_API.tests.Web_Scraping.phase5_fakes import make_harness


@pytest.mark.integration
@pytest.mark.asyncio
async def test_best_first_metadata_exposes_relevance_and_ordering_scores():
    base = "http://example.com"
    fixture = make_harness(
        profile="enhanced_recursive",
        outcomes=[
            {"url": base, "links": ["/a"]},
            {"url": base + "/a"},
        ],
    )
    res = await fixture.run(max_pages=2, max_depth=2)
    assert len(res) == 2
    md = res[1]["metadata"]
    assert md["crawl_strategy"] == "best_first"
    assert md["score_type"] == "composite_relevance"
    assert md["ordering_score_type"] == "path_depth"
    assert isinstance(md["score"], float)
    assert isinstance(md["ordering_score"], float)
    assert md["score"] != md["ordering_score"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fifo_metadata_is_strategy_tagged_and_keeps_score_fields():
    base = "http://example.com/base"
    fixture = make_harness(
        profile="enhanced_recursive",
        outcomes=[
            {"url": base, "links": [base + "/a", base + "/b"]},
            {"url": base + "/a"},
            {"url": base + "/b"},
        ],
    )
    res = await fixture.run(max_pages=3, max_depth=2, crawl_strategy="default")
    assert len(res) == 3
    md = res[1]["metadata"]
    assert md["crawl_strategy"] == "default"
    assert md["score_type"] == "composite_relevance"
    assert md["ordering_score_type"] == "path_depth"
    assert isinstance(md["score"], float)
    assert isinstance(md["ordering_score"], float)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_best_first_path_depth_guard_is_relative_to_base_path():
    base = "http://example.com/docs/v1"
    child = base + "/topic"
    fixture = make_harness(
        profile="enhanced_recursive",
        outcomes=[
            {"url": base, "links": [child, child + "/deep"]},
            {"url": child},
        ],
    )
    res = await fixture.run(max_pages=5, max_depth=1)
    assert [r["url"] for r in res] == [base, child]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_best_first_strict_policy_skips_candidate_on_robots_error():
    base = "http://example.com"
    blocked = base + "/blocked"
    fixture = make_harness(
        profile="enhanced_recursive",
        outcomes=[
            {"url": base, "links": [blocked]},
        ],
    )
    fixture.denied_urls.add(blocked)
    res = await fixture.run(max_pages=5, max_depth=2)
    assert [r["url"] for r in res] == [base]
    assert any(call["url"] == blocked and call["respect_robots"] for call in fixture.policy_calls)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["default", "best_first"])
async def test_phase5_failed_children_are_omitted_without_consuming_success_capacity(strategy):
    from tldw_Server_API.tests.Web_Scraping.phase5_fakes import make_harness

    root = "https://example.com/blog/start"
    harness = make_harness(
        profile="enhanced_recursive",
        outcomes=[
            {"url": root, "links": ["/blog/bad", "/blog/good"]},
            {"url": "https://example.com/blog/bad", "extraction_successful": False, "error": "fixture failure"},
            {"url": "https://example.com/blog/good", "links": ["/blog/last"]},
            {"url": "https://example.com/blog/last"},
        ],
    )
    result = await harness.run(max_pages=3, max_depth=2, crawl_strategy=strategy)
    assert [article["url"] for article in result] == [
        root,
        "https://example.com/blog/good",
        "https://example.com/blog/last",
    ]
    assert harness.attempted_urls == [
        root,
        "https://example.com/blog/bad",
        "https://example.com/blog/good",
        "https://example.com/blog/last",
    ]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["default", "best_first"])
async def test_phase5_seed_relative_depth_filters_robots_and_exact_scores(strategy):
    from tldw_Server_API.tests.Web_Scraping.phase5_fakes import make_harness

    base = "https://example.com/docs/v1"
    child = f"{base}/topic"
    harness = make_harness(
        profile="enhanced_recursive",
        outcomes=[
            {
                "url": base,
                "links": [
                    child,
                    child,
                    f"{child}/deep",
                    f"{base}/blocked",
                    f"{base}/manual.pdf",
                    "https://external.example/a",
                ],
            },
            {"url": child},
        ],
    )
    harness.denied_urls.add(f"{base}/blocked")
    result = await harness.run(max_pages=8, max_depth=1, crawl_strategy=strategy)
    assert [article["url"] for article in result] == [base, child]
    assert result[1]["metadata"] == {
        "nested": {"labels": ["baseline"]},
        "depth": 1,
        "parent_url": base,
        "score": pytest.approx(5 / 6),
        "ordering_score": 1.0,
        "score_type": "composite_relevance",
        "ordering_score_type": "path_depth",
        "crawl_strategy": strategy,
    }
    candidate_calls = [call for call in harness.policy_calls if call["stage"] == "discovery"]
    assert [call["url"] for call in candidate_calls] == [child, f"{base}/blocked"]
    assert all(call["respect_robots"] is True for call in candidate_calls)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["default", "best_first"])
async def test_crawl_keeps_first_resolved_url_and_distinguishes_material_variants(strategy):
    base = "https://example.com/docs/start"
    first = "https://EXAMPLE.com:443/docs/list?tag=b&tag=a&utm_source=first#top"
    expected = [
        first,
        "https://example.com/docs/list?tag=a&tag=b",
        "https://example.com/docs/list;edition=1",
        "https://example.com/docs/list;edition=2",
        "https://example.com/docs/list",
        "https://example.com/docs/list/",
        "https://example.com/docs//list",
        "https://example.com/docs/list?q=a%2Fb",
        "https://example.com/docs/list?q=a/b",
    ]
    links = [
        first,
        "list?tag=b&tag=a#other",
        "list?tag=b&tag=a&utm_medium=second",
        "list?tag=a&tag=b",
        "list;edition=1",
        "list;edition=2",
        "list",
        "list",
        "list/",
        "/docs//list",
        "list?q=a%2Fb",
        "list?q=a/b",
    ]
    harness = make_harness(
        profile="enhanced_recursive",
        outcomes=[{"url": base, "links": links}, *({"url": url} for url in expected)],
    )
    result = await harness.run(max_pages=20, max_depth=2, crawl_strategy=strategy)
    assert sorted(harness.attempted_urls) == sorted([base, *expected])
    assert [row["url"] for row in result] == harness.attempted_urls
    assert all(row["metadata"]["parent_url"] == base for row in result[1:])


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["default", "best_first"])
async def test_dotted_parent_retains_extensionless_child_and_skips_binary(strategy):
    base = "https://example.com/api"
    guide = "https://example.com/api/v1.2/guide"
    harness = make_harness(
        profile="enhanced_recursive",
        outcomes=[{"url": base, "links": ["/api/v1.2/guide", "/api/v1.2/manual.pdf"]}, {"url": guide}],
    )
    result = await harness.run(max_pages=3, max_depth=2, crawl_strategy=strategy)
    assert harness.attempted_urls == [base, guide]
    assert [row["url"] for row in result] == [base, guide]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_crawl_filters_ignore_fragments_tracking_and_non_leaf_extensions():
    base = "https://example.com/docs/start"
    links = [
        "/docs/guide#account",
        "/docs/article?utm_campaign=register&ref=cart",
        "/docs.pdf/overview",
        "/docs/manual?download=book.pdf#login",
        "/docs/file.pdf",
    ]
    expected = [
        "https://example.com/docs/guide#account",
        "https://example.com/docs/article?utm_campaign=register&ref=cart",
        "https://example.com/docs.pdf/overview",
        "https://example.com/docs/manual?download=book.pdf#login",
    ]
    harness = make_harness(
        profile="enhanced_recursive",
        outcomes=[{"url": base, "links": links}, *({"url": url} for url in expected)],
    )
    result = await harness.run(max_pages=10, max_depth=2, crawl_strategy="default")
    assert sorted(harness.attempted_urls) == sorted([base, *expected])
    assert sorted(row["url"] for row in result) == sorted([base, *expected])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_crawl_visit_score_matches_normalized_discovery_score_with_keywords():
    base = "https://example.com/docs/start"
    noisy = "https://example.com/docs/guide?utm_campaign=quantum#quantum"
    clean = "https://example.com/docs/guide"
    matching = "https://example.com/docs/quantum"
    noisy_harness = make_harness(
        profile="enhanced_recursive",
        outcomes=[{"url": base, "links": [noisy, matching]}, {"url": noisy}, {"url": matching}],
    )
    noisy_harness.config.update({"web_crawl_enable_keyword_scorer": True, "web_crawl_keywords": "quantum"})
    clean_harness = make_harness(
        profile="enhanced_recursive",
        outcomes=[{"url": base, "links": [clean]}, {"url": clean}],
    )
    clean_harness.config.update({"web_crawl_enable_keyword_scorer": True, "web_crawl_keywords": "quantum"})
    noisy_rows = await noisy_harness.run(max_pages=5, max_depth=2, crawl_strategy="default")
    clean_rows = await clean_harness.run(max_pages=5, max_depth=2, crawl_strategy="default")
    noisy_meta = next(row["metadata"] for row in noisy_rows if row["url"] == noisy)
    clean_meta = next(row["metadata"] for row in clean_rows if row["url"] == clean)
    matching_meta = next(row["metadata"] for row in noisy_rows if row["url"] == matching)
    assert noisy_meta["score"] == clean_meta["score"]
    assert matching_meta["score"] > noisy_meta["score"]
