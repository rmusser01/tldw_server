import pytest

from tldw_Server_API.app.core.RAG.rag_service.advanced_cache import AdvancedAgenticCache

pytestmark = pytest.mark.unit


def test_advanced_agentic_cache_get_set_and_invalidate_prefix():
    now = 0
    cache = AdvancedAgenticCache(clock=lambda: now)

    ns = "ephemeral_chunk"
    key1 = "docA|qhash1"
    key2 = "docA|qhash2"
    val1 = {"v": 1}
    val2 = {"v": 2}

    # Initially empty
    assert cache.get(ns, key1) is None

    # Set and get
    cache.set(ns, key1, val1, ttl_sec=60)
    assert cache.get(ns, key1) == val1

    # Set another key with same prefix
    cache.set(ns, key2, val2, ttl_sec=60)
    assert cache.get(ns, key2) == val2

    # Invalidate by prefix
    removed = cache.invalidate_prefix(ns, "docA|")
    assert removed >= 2
    assert cache.get(ns, key1) is None
    assert cache.get(ns, key2) is None

    # Expire exactly on the boundary.
    cache.set(ns, "short", {"v": 3}, ttl_sec=1)
    assert cache.get(ns, "short") == {"v": 3}
    now = 1
    assert cache.get(ns, "short") is None


def test_evicts_expired_entries_before_live_lru_across_namespaces():
    now = 0
    cache = AdvancedAgenticCache(max_entries=2, clock=lambda: now)
    cache.set("a", "live", "keep")
    cache.set("b", "expired", "gone", ttl_sec=1)
    now = 2
    cache.set("a", "second", "also live")
    assert cache.invalidate_prefix("b", "") == 0
    assert cache.get("a", "live") == "keep"
    cache.set("b", "third", "newest")
    assert cache.get("a", "second") is None
    assert cache.get("a", "live") == "keep"
    assert cache.get("b", "third") == "newest"
