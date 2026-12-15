"""Measure Git tree and blob reads against real Jobs, Notes, and catalog transactions."""

import base64
import hashlib
from typing import Any

import pytest

from tldw_Server_API.app.core.Ingestion_Sources import git_repository
from tldw_Server_API.app.core.Ingestion_Sources.service import (
    create_source,
    list_source_items,
    update_source_item_state,
)
from tldw_Server_API.app.services import ingestion_sources_worker as worker
from tldw_Server_API.tests.Ingestion_Sources.integration.test_attempt_recovery import (
    Crash,
    acquire,
    enqueue,
    process,
)
from tldw_Server_API.tests.Ingestion_Sources.integration.test_attempt_recovery import (
    runtime as runtime,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


def blob_id(data: bytes) -> str:
    """Return the Git object ID of the raw bytes, before text decoding."""
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()


class Repository:
    """Serve only the fake repository's tree and immutable blobs."""

    def __init__(self) -> None:
        self.files = {"first.md": b"one", "second.txt": b"two"}
        self.calls: list[str] = []
        self.unavailable: set[str] = set()

    def get(self, url: str, **kwargs: Any) -> dict[str, Any]:
        """Capture requests at the provider boundary."""
        if url.endswith("/git/trees/main?recursive=1"):
            self.calls.append("tree")
            return {
                "tree": [
                    {
                        "path": path,
                        "type": "blob",
                        "sha": blob_id(data),
                        "size": len(data),
                        "url": f"https://api.github.com/repos/example/project/git/blobs/{blob_id(data)}",
                    }
                    for path, data in self.files.items()
                ]
            }
        sha = url.rsplit("/", 1)[1]
        self.calls.append(sha)
        if sha in self.unavailable:
            raise git_repository.GitHubAPIError("unavailable")
        data = next(data for data in self.files.values() if blob_id(data) == sha)
        return {"sha": sha, "encoding": "base64", "content": base64.b64encode(data).decode()}


@pytest.fixture
async def repository(runtime, monkeypatch):
    """Use a remote-mode source with an in-memory provider and isolated local stores."""
    _, catalog, jm = runtime
    repo = Repository()
    monkeypatch.setattr(git_repository, "_github_api_get_json", repo.get)
    async with catalog.transaction() as db:
        source = await create_source(
            db,
            user_id=1,
            payload={
                "source_type": "git_repository",
                "sink_type": "notes",
                "policy": "canonical",
                "config": {
                    "mode": "remote_github_repo",
                    "repo_url": "https://github.com/example/project",
                    "ref": "main",
                },
            },
        )
    source_id = source["id"]

    async def sync():
        repo.calls.clear()
        enqueue(jm, source_id)
        job = acquire(jm)
        await process(jm, job, source_id)
        result = jm.get_job(job["id"])["result"]
        async with catalog.transaction() as db:
            items = await list_source_items(db, source_id=source_id)
        return result, {item["normalized_relative_path"]: item for item in items}

    return repo, sync, source_id


async def test_unchanged_and_one_file_update(repository):
    """A repeated scan needs only the tree, then only the changed blob."""
    repo, sync, _ = repository
    _, original = await sync()
    assert repo.calls == ["tree", blob_id(b"one"), blob_id(b"two")]
    result, unchanged = await sync()
    assert repo.calls == ["tree"]
    assert result["unchanged"] == 2
    assert unchanged == original
    repo.files["second.txt"] = b"new"
    result, updated = await sync()
    assert repo.calls == ["tree", blob_id(b"new")]
    assert result["changed"] == result["unchanged"] == 1
    assert updated["first.md"] == original["first.md"]
    assert updated["second.txt"]["binding"]["note_id"] == original["second.txt"]["binding"]["note_id"]


async def test_duplicate_blobs_keep_independent_bindings_and_deletions(repository):
    """Identical bytes at two paths have independent note lifecycles."""
    repo, sync, _ = repository
    repo.files["first.md"] = repo.files["second.txt"] = b"caf\xe9"
    result, items = await sync()
    assert repo.calls == ["tree", blob_id(b"caf\xe9")]
    assert result["created"] == 2
    assert items["first.md"]["binding"]["note_id"] != items["second.txt"]["binding"]["note_id"]
    del repo.files["first.md"]
    result, after = await sync()
    assert repo.calls == ["tree"]
    assert result["deleted"] == result["unchanged"] == 1
    assert not after["first.md"]["present_in_source"]
    assert after["second.txt"] == items["second.txt"]


@pytest.mark.parametrize("failure", ["download", "sink"])
async def test_retry_degraded_path_even_if_tree_reverts(repository, monkeypatch, failure):
    """A prior hash match must not leave a recovered item permanently degraded."""
    repo, sync, _ = repository
    _, original = await sync()
    repo.files["first.md"] = b"changed"
    if failure == "download":
        repo.unavailable.add(blob_id(b"changed"))

    def broken_sink(**kwargs):
        raise ValueError("unavailable")

    with monkeypatch.context() as patch:
        if failure == "sink":
            patch.setattr(worker, "_apply_change_to_sink", broken_sink)
        result, items = await sync()
    assert result["degraded_items"] == 1
    assert items["first.md"]["binding"] == original["first.md"]["binding"]
    repo.files["first.md"] = b"one"
    result, items = await sync()
    assert repo.calls == ["tree", blob_id(b"one")]
    assert result["degraded_items"] == 0
    assert items["first.md"]["sync_status"] == "sync_managed"
    await sync()
    assert repo.calls == ["tree"]


async def test_legacy_and_policy_refresh_use_content_hash_without_rewriting_notes(repository, runtime, monkeypatch):
    """An equal text hash upgrades the binding once without incrementing the note version."""
    repo, sync, _ = repository
    _, original = await sync()
    _, catalog, _ = runtime
    first = original["first.md"]
    binding = first["binding"].copy()
    binding.pop("git_blob", None)
    async with catalog.transaction() as db:
        await update_source_item_state(db, item_id=first["id"], sync_status="sync_managed", binding=binding)
    result, refreshed = await sync()
    assert repo.calls == ["tree", blob_id(b"one")]
    assert result["unchanged"] == 2
    assert refreshed["first.md"]["binding"] == first["binding"]
    monkeypatch.setattr(git_repository, "_GITHUB_EXTRACTION_POLICY", "future")
    result, updated = await sync()
    assert repo.calls == ["tree", blob_id(b"one"), blob_id(b"two")]
    assert result["processed"] == 0
    assert updated["first.md"]["binding"]["current_version"] == binding["current_version"]
    await sync()
    assert repo.calls == ["tree"]


async def test_unacknowledged_note_update_blocks_stale_catalog_reuse(repository, runtime, monkeypatch):
    """After a crash and upstream revert, recovery must apply actual text to the newer note."""
    repo, sync, source_id = repository
    _, catalog, jm = runtime
    _, original = await sync()
    repo.files["first.md"] = b"changed"
    enqueue(jm, source_id)
    job = acquire(jm)

    async def crash_after_product(*args, **kwargs):
        raise Crash()

    with monkeypatch.context() as patch:
        patch.setattr(worker, "upsert_source_item", crash_after_product)
        with pytest.raises(Crash):
            await process(jm, job, source_id)
    assert jm.release_job(job["id"], worker_id="w", lease_id=job["lease_id"], enforce=True)
    repo.files["first.md"] = b"one"
    repo.calls.clear()
    await process(jm, acquire(jm), source_id)
    assert repo.calls == ["tree", blob_id(b"one")]
    async with catalog.transaction() as db:
        items = await list_source_items(db, source_id=source_id)
    assert items[0]["sync_status"] == "sync_managed"
    notes = worker._create_sink_db(sink_type="notes", user_id=1)
    note = notes.get_note_by_id(original["first.md"]["binding"]["note_id"])
    assert note["content"] == "one"
    assert note["version"] == 3


async def test_duplicate_download_failure_is_limited_to_one_attempt_per_sync(repository):
    """Keep independent failures and retry the shared blob once on the next scan."""
    repo, sync, _ = repository
    repo.files["first.md"] = repo.files["second.txt"] = b""
    repo.unavailable.add(blob_id(b""))
    result, failed = await sync()
    assert repo.calls == ["tree", blob_id(b"")]
    assert result["degraded_items"] == len(failed) == 2
    repo.unavailable.clear()
    result, recovered = await sync()
    assert repo.calls == ["tree", blob_id(b"")]
    assert result["degraded_items"] == 0
    assert len({item["binding"]["note_id"] for item in recovered.values()}) == 2
    await sync()
    assert repo.calls == ["tree"]


async def test_wrong_blob_bytes_never_seed_reuse(repository, monkeypatch):
    """A same-sized response for another blob cannot become a durable identity."""
    repo, sync, _ = repository

    def mismatched_blob(url: str, **kwargs: Any) -> dict[str, Any]:
        payload = repo.get(url, **kwargs)
        if url.endswith(blob_id(b"one")):
            payload["content"] = base64.b64encode(b"two").decode()
        return payload

    with monkeypatch.context() as patch:
        patch.setattr(git_repository, "_github_api_get_json", mismatched_blob)
        result, items = await sync()
    assert result["ingestion_failed_items"] == 1
    assert not items["first.md"]["binding"]
    await sync()
    assert repo.calls == ["tree", blob_id(b"one")]
