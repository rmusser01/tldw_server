"""Tests for ingest dedup candidate indexing (TASK-13519, Batch 7 Stage 7).

``ChromaDBManager._dedupe_text_chunks`` compares each chunk only with the
canonical chunks it could possibly match. Canonical chunks are indexed by
every shingle; a chunk is probed with its rarest shingles, which is enough
because a Jaccard duplicate shares a large share of them. A SimHash band
index serves the SimHash rule. These tests pin that the indexed scan returns
exactly what the original all-pairs scan returned. An earlier version
restricted both rules to SimHash band-mates, which silently stopped
detecting Jaccard duplicates whose SimHashes differed, short texts especially.
"""

from __future__ import annotations

import gc
import hashlib
import random
import re
import time

import pytest

pytestmark = [pytest.mark.unit]

_K = 7  # shingle size, as in the implementation


def _shingles(s: str) -> set[str]:
    s = s or ""
    if len(s) < _K:
        return {s}
    return {s[i:i + _K] for i in range(0, len(s) - _K + 1)}


def _simhash64(s: str) -> int:
    """The implementation's SimHash, copied so the reference is independent of the candidate index."""
    words = [w for w in re.split(r"\W+", s.lower()) if w]
    if not words:
        return 0

    def grams(w: str) -> list[str]:
        g = set()
        w2 = f"^{w}$"
        for n in (2, 3):
            if len(w2) >= n:
                for i in range(len(w2) - n + 1):
                    g.add(w2[i:i + n])
        return list(g) or [w]

    bits = [0] * 64
    for w in words:
        for f in grams(w):
            h = int(hashlib.sha1(f.encode("utf-8"), usedforsecurity=False).hexdigest()[:16], 16)
            for b in range(64):
                bits[b] += 1 if (h >> b) & 1 else -1
    return sum(1 << b for b in range(64) if bits[b] >= 0)


def _hamming(a: int, b: int) -> int:
    x, c = a ^ b, 0
    while x:
        x &= x - 1
        c += 1
    return c


def _all_pairs_reference(chunks, threshold, *, use_simhash=True, hamming_threshold=3):
    """The original O(n^2) scan: every chunk against every canonical chunk, Jaccard then SimHash."""
    canon, dmap, filtered = [], {}, []
    for ch in chunks:
        txt = ch.get("text") or ""
        uid = str(ch["metadata"]["chunk_uid"])
        sh = _shingles(txt)
        sh_val = _simhash64(txt) if use_simhash else 0
        is_dup = False
        for cuid, cset, csim in canon:
            inter = len(sh & cset)
            union = max(1, len(sh | cset))
            if inter / union >= threshold:
                dmap[uid] = cuid
                is_dup = True
                break
            if use_simhash and sh_val and csim and _hamming(sh_val, csim) <= hamming_threshold:
                dmap[uid] = cuid
                is_dup = True
                break
        if not is_dup:
            canon.append((uid, sh, sh_val))
            filtered.append(ch)
    return filtered, dmap


def _dedupe_config(monkeypatch, *, use_simhash=True, hamming_threshold=3):
    """Pin the two dedup knobs. The function imports ``settings`` from the config module
    when it runs, and the real object forwards attribute writes to the loaded config, so a
    stub is put on the module for the test."""
    from types import SimpleNamespace

    import tldw_Server_API.app.core.config as config_module

    overrides = {
        "INGEST_DEDUP_USE_SIMHASH": use_simhash,
        "INGEST_SIMHASH_HAMMING_THRESHOLD": hamming_threshold,
    }
    monkeypatch.setattr(
        config_module,
        "settings",
        SimpleNamespace(get=lambda key, default=None: overrides[key] if key in overrides else default),
    )


def _manager():
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    manager = ChromaDBManager.__new__(ChromaDBManager)
    manager.user_id = "dedup-test"
    return manager


def _chunks(texts):
    return [{"text": t, "metadata": {"chunk_uid": f"c{i}", "chunk_index": i}} for i, t in enumerate(texts)]


def _long_text(rng: random.Random) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    return " ".join("".join(rng.choice(alphabet) for _ in range(rng.randrange(4, 12))) for _ in range(40))


def _mixed_texts(n: int, seed: int) -> list[str]:
    """Long random text, near-duplicates, short texts from a tiny vocabulary, and boilerplate."""
    rng = random.Random(seed)
    small = ["the run", "was paused", "by its owner", "until", "a step", "is approved", "retry", "later"]
    boilerplate = ["Chapter 1 - Overview http://example.invalid/doc/v1 page 1 of 12"]
    texts: list[str] = []
    for _ in range(n):
        kind = rng.random()
        if kind < 0.55:
            texts.append(_long_text(rng))
        elif kind < 0.75 and texts:
            words = rng.choice(texts[: max(1, len(texts) - 1)]).split()
            if not words:
                words = ["abc", "def"]
            choice = rng.random()
            if choice < 0.4:
                words[0] += "x"
            elif choice < 0.7:
                words[rng.randrange(len(words))] = "zzq"
            else:
                words.append("extra")
            texts.append(" ".join(words))
        elif kind < 0.9:
            texts.append(" ".join(rng.choice(small) for _ in range(rng.randrange(2, 9))))
        elif kind < 0.96:
            texts.append(rng.choice(boilerplate))
        else:
            texts.append(rng.choice(["", "a", "ab", "short text"]))
    return texts


@pytest.mark.parametrize("use_simhash,hamming_threshold", [(True, 3), (True, 5), (False, 3)])
@pytest.mark.parametrize("threshold", [0.7, 0.9])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_indexed_scan_matches_all_pairs_scan(monkeypatch, use_simhash, hamming_threshold, threshold, seed):
    """Same filtered chunks, same duplicate map and same canonical choice as the all-pairs scan."""
    _dedupe_config(monkeypatch, use_simhash=use_simhash, hamming_threshold=hamming_threshold)
    chunks = _chunks(_mixed_texts(260, seed))

    filtered, dmap = _manager()._dedupe_text_chunks(chunks, threshold=threshold)
    ref_filtered, ref_dmap = _all_pairs_reference(
        chunks, threshold, use_simhash=use_simhash, hamming_threshold=hamming_threshold
    )

    assert dmap == ref_dmap
    assert [c["metadata"]["chunk_uid"] for c in filtered] == [c["metadata"]["chunk_uid"] for c in ref_filtered]
    # The fixture really contains duplicates, so an empty map on both sides proves nothing.
    assert ref_dmap


def test_short_near_duplicate_is_detected():
    """A short chunk and the same words plus one more: high shingle overlap, a different SimHash."""
    filtered, dmap = _manager()._dedupe_text_chunks(
        _chunks(["abc def ghi jkl mno", "abc def ghi jkl mno pqr", "completely different text"]), threshold=0.7
    )
    assert dmap.get("c1") == "c0"
    assert len(filtered) == 2


def test_planted_near_duplicates_are_flagged():
    rng = random.Random(3)
    texts = [_long_text(rng) for _ in range(200)]
    for src, dst in [(0, 100), (5, 150), (10, 160)]:
        words = texts[src].split()
        words[0] += "x"
        texts[dst] = " ".join(words)

    filtered, dmap = _manager()._dedupe_text_chunks(_chunks(texts), threshold=0.9)

    assert dmap.get("c100") == "c0"
    assert dmap.get("c150") == "c5"
    assert dmap.get("c160") == "c10"
    assert len(filtered) == 200 - 3


def test_distinct_text_is_not_flagged():
    rng = random.Random(11)
    texts = [_long_text(rng) for _ in range(600)]

    filtered, dmap = _manager()._dedupe_text_chunks(_chunks(texts), threshold=0.9)

    assert dmap == {}
    assert len(filtered) == 600


def test_ieee754_ceil_boundary_threshold_055_len_100(monkeypatch):
    """Regression: 0.55 * 100 == 55.00000000000001 in IEEE-754 float; ceil gave 56 instead of 55."""
    _dedupe_config(monkeypatch, use_simhash=False, hamming_threshold=0)
    # Build strings with 7-char shingle sets of exact sizes 55 (shared) and 100
    # (55 shared + 45 unique). Unique shingles have frequency 1 while shared
    # shingles have frequency 2, so the 45 unique shingles sort FIRST in probe.
    # With the old off-by-one bug (required=56 -> probe len 45), none of the 55
    # shared shingles were probed and c1 was missed despite Jaccard == 55/100 == 0.55.
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def _unique_shingle_text(target_shingles: int, offset: int) -> str:
        # Generate a string where every 7-char window is distinct.
        parts = []
        idx = offset
        while len("".join(parts)) < target_shingles + _K - 1:
            token = f"{alphabet[idx // 62]}{alphabet[idx % 62]}."
            parts.append(token)
            idx += 1
        text = "".join(parts)[: target_shingles + _K - 1]
        assert len(_shingles(text)) == target_shingles
        return text

    shared_text = _unique_shingle_text(55, offset=0)
    # Append 45 more distinct shingles so combined has exactly 100 shingles
    # (55 shared with shared_text, 45 unique to extended_text).
    tail = _unique_shingle_text(60, offset=400)
    extended_text = shared_text
    for ch in tail:
        candidate = extended_text + ch
        if len(_shingles(candidate)) > len(_shingles(extended_text)):
            extended_text = candidate
        if len(_shingles(extended_text)) == 100:
            break
    sh_a = _shingles(shared_text)
    sh_b = _shingles(extended_text)
    assert len(sh_a) == 55
    assert len(sh_b) == 100
    assert len(sh_a & sh_b) == 55
    assert len(sh_a & sh_b) / len(sh_a | sh_b) == 0.55

    chunks = _chunks([shared_text, extended_text])
    filtered, dmap = _manager()._dedupe_text_chunks(chunks, threshold=0.55)
    ref_filtered, ref_dmap = _all_pairs_reference(chunks, 0.55, use_simhash=False, hamming_threshold=0)

    assert ref_dmap == {"c1": "c0"}
    assert dmap == ref_dmap
    assert [c["metadata"]["chunk_uid"] for c in filtered] == [c["metadata"]["chunk_uid"] for c in ref_filtered]


def test_zero_threshold_matches_all_pairs(monkeypatch):
    """Regression: threshold <= 0 matches all canonical chunks rather than probing only 1 shingle."""
    _dedupe_config(monkeypatch, use_simhash=False, hamming_threshold=0)
    chunks = _chunks(["completely alpha text", "totally beta content", "gamma delta epsilon"])
    filtered, dmap = _manager()._dedupe_text_chunks(chunks, threshold=0.0)
    ref_filtered, ref_dmap = _all_pairs_reference(chunks, 0.0, use_simhash=False, hamming_threshold=0)

    assert ref_dmap == {"c1": "c0", "c2": "c0"}
    assert dmap == ref_dmap
    assert [c["metadata"]["chunk_uid"] for c in filtered] == [c["metadata"]["chunk_uid"] for c in ref_filtered]


@pytest.mark.performance
def test_candidate_search_grows_linearly_not_quadratically():
    """Doubling the chunks about doubles the indexed scan and more than triples the all-pairs scan.

    Measured on this fixture: indexed 2.0x, 2.1x, 2.0x per doubling from 200 to
    1600 chunks; all-pairs 2.9x, 3.3x, 3.6x, heading for 4x. Each chunk's SimHash
    is linear work the rules need anyway, so the speed-up is not a fixed
    multiple: it widens with the document (1.6x at 200 chunks, 6.3x at 1600).
    Ratios of CPU time, so waiting for a busy machine does not count.
    """
    rng = random.Random(11)
    large = _chunks([_long_text(rng) for _ in range(800)])
    small = large[:400]

    def once(run, chunks):
        # A full collection scans the whole suite's heap and lands in one timing but not the other.
        gc.disable()
        try:
            started = time.thread_time()
            run(chunks)
            return time.thread_time() - started
        finally:
            gc.enable()

    def seconds(run, chunks, tries=3):
        # The fastest try counts: a busy or throttled core only ever adds time.
        return min(once(run, chunks) for _ in range(tries))

    indexed = lambda chunks: _manager()._dedupe_text_chunks(chunks, threshold=0.9)
    all_pairs = lambda chunks: _all_pairs_reference(chunks, 0.9)
    indexed(small[:2])  # The first call pays one-off setup; keep it out of the ratios.
    indexed_growth = seconds(indexed, large) / seconds(indexed, small)
    # One try for the slowest scan: extra time there cannot fail the test.
    all_pairs_growth = seconds(all_pairs, large, tries=1) / seconds(all_pairs, small)

    assert all_pairs_growth > 2.6, all_pairs_growth
    assert indexed_growth < all_pairs_growth / 1.3, (indexed_growth, all_pairs_growth)
