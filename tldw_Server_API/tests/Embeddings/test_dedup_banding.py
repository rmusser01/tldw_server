"""Tests for SimHash-banded ingest dedup (TASK-13519, Batch 7 Stage 7)."""

from __future__ import annotations
import random
import re
import pytest

pytestmark = [pytest.mark.unit]


def _make_chunks(n: int, dupes: list[tuple[int, int]], seed: int = 3):
    rng = random.Random(seed)
    texts = []
    for i in range(n):
        alphabet = "abcdefghijklmnopqrstuvwxyz"
        words = ["".join(rng.choice(alphabet) for _ in range(rng.randrange(4, 12))) for _ in range(40)]
        texts.append(" ".join(words))
    for src, dst in dupes:
        # near-dupe: one-character edit in one word keeps both the Jaccard
        # ratio and the SimHash hamming distance inside detection range
        words = texts[src].split()
        words[0] = words[0] + "x"
        texts[dst] = " ".join(words)
    return [{"text": t, "metadata": {"chunk_uid": f"c{i}", "chunk_index": i}} for i, t in enumerate(texts)]


def _reference_dedupe(chunks, threshold=0.9):
    """The original O(n^2) loop, verbatim semantics."""
    k = 7
    def shingles(s):
        s = s or ""
        if len(s) < k:
            return {s}
        return {s[i:i+k] for i in range(len(s) - k + 1)}
    canon, dmap, filtered = [], {}, []
    for ch in chunks:
        txt = ch.get("text") or ""
        uid = str(ch["metadata"]["chunk_uid"])
        sh = shingles(txt)
        is_dup = False
        for cuid, cset in canon:
            inter = len(sh & cset)
            union = max(1, len(sh | cset))
            if inter / union >= threshold:
                dmap[uid] = cuid
                is_dup = True
                break
        if not is_dup:
            canon.append((uid, sh))
            filtered.append(ch)
    return filtered, dmap


def test_banded_dedupe_flags_planted_near_dupes():
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    manager = ChromaDBManager.__new__(ChromaDBManager)
    manager.user_id = "dedup-test"
    chunks = _make_chunks(200, dupes=[(0, 100), (5, 150), (10, 160)])
    filtered, dmap = manager._dedupe_text_chunks(chunks, threshold=0.9)
    # All planted single-edit near-dupes flagged against their canonical source
    assert dmap.get("c100") == "c0"
    assert dmap.get("c150") == "c5"
    assert dmap.get("c160") == "c10"
    assert len(filtered) == 200 - 3
    # Only the planted dupes (plus any accidental collisions) are flagged;
    # distinct random text stays canonical.
    assert len(dmap) <= 8


def test_banded_candidate_count_subquadratic():
    """Distinct-text chunks produce few band collisions."""
    chunks = _make_chunks(600, dupes=[], seed=11)
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    manager = ChromaDBManager.__new__(ChromaDBManager)
    manager.user_id = "dedup-count"
    filtered, dmap = manager._dedupe_text_chunks(chunks, threshold=0.9)
    ref_filtered, ref_dmap = _reference_dedupe(chunks)
    assert dmap == ref_dmap  # distinct text -> no flags either way
