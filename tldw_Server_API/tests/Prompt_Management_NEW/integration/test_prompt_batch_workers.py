"""Request-scoped prompt batch execution, indexed import and duplicate policy."""

import asyncio
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import prompts
from tldw_Server_API.app.api.v1.schemas.prompt_schemas import PromptBulkKeywordsRequest, PromptImportRequest
from tldw_Server_API.app.core.DB_Management.Prompts_DB import DatabaseError, PromptsDatabase

pytestmark = pytest.mark.integration


@pytest.fixture
def library(tmp_path):
    db = PromptsDatabase(tmp_path / "library.sqlite", "prompt-batch")
    try:
        yield db
    finally:
        db.close_connection()


def batch(*names, skip=False):
    return PromptImportRequest(
        prompts=[{"name": name, "content": str(index)} for index, name in enumerate(names)],
        skip_duplicates=skip,
    )


@pytest.mark.parametrize(
    ("path", "operation", "payload", "expected"),
    [
        (
            "import",
            "add_prompt",
            {"prompts": [{"name": "New", "details": "test"}]},
            {"imported": 1, "failed": 0, "skipped": 0, "prompt_ids": [2]},
        ),
        (
            "bulk/delete",
            "soft_delete_prompt",
            {"prompt_ids": [99, 1, 1, 88]},
            {"deleted": 1, "failed": 3, "failed_ids": [99, 1, 88]},
        ),
        (
            "bulk/keywords",
            "fetch_existing_prompt_ids",
            {"prompt_ids": [99, 1, 88], "add_keywords": ["tag"]},
            {"updated": 1, "failed": 2, "failed_ids": [99, 88]},
        ),
    ],
)
async def test_loop_progress_and_worker_connection_release(library, monkeypatch, path, operation, payload, expected):
    library.add_prompt("original", None, "content")
    caller = library.get_connection()
    app = FastAPI()
    app.include_router(prompts.router, prefix="/prompts")
    app.dependency_overrides[prompts.verify_prompts_user] = lambda: True
    app.dependency_overrides[prompts.get_prompts_db_for_user] = lambda: library
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    tick = threading.Event()
    observed = []
    original = getattr(library, operation)

    def delayed(*args, **kwargs):
        if not observed:
            handle = library.get_connection()
            loop.call_soon_threadsafe(started.set)
            observed.append((handle, tick.wait(2)))
        return original(*args, **kwargs)

    async def heartbeat():
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.sleep(0)
        tick.set()

    monkeypatch.setattr(library, operation, delayed)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response, _ = await asyncio.gather(client.post("/prompts/" + path, json=payload), heartbeat())
    assert response.json() == expected
    handle, progressed = observed[0]
    assert progressed
    assert caller is not handle
    assert caller.execute("SELECT 1").fetchone()[0] == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        handle.execute("SELECT 1")


async def test_unique_import_does_not_load_existing_library(library, monkeypatch):
    with library.transaction():
        for index in range(1000):
            library.add_prompt(f"other {index}", None, "body")
    statements = []
    returned_names = []
    original = library.get_connection

    def record_row(cursor, values):
        row = sqlite3.Row(cursor, values)
        columns = row.keys()
        if "name" in columns:
            returned_names.append(row["name"])
        return row

    def trace():
        conn = original()
        conn.row_factory = record_row
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(library, "get_connection", trace)
    result = await prompts.import_prompts_api(batch("distinct"), db=library)
    assert result.imported == 1
    reads = [" ".join(sql.upper().split()) for sql in statements if "FROM PROMPTS " in sql.upper()]
    assert reads
    assert not any(sql.startswith("SELECT NAME FROM PROMPTS") and " WHERE " not in sql for sql in reads)
    assert any("WHERE NAME" in sql and "'DISTINCT'" in sql for sql in reads)
    assert len(returned_names) <= 3
    assert not any(name.startswith("other ") for name in returned_names)


@pytest.mark.parametrize("skip", [False, True])
async def test_mixed_names_keep_order_and_reserve_deleted_storage_alias(library, skip):
    library.add_prompt("used", None, "content")
    library.add_prompt("duplicate 2 - used", None, "content")
    prompt_id, _, _ = library.add_prompt("gone", None, "content")
    library.soft_delete_prompt(prompt_id)
    payload = batch(" used ", "new", "used", "new", "gone", "Deleted-gone", skip=skip)
    result = await prompts.import_prompts_api(payload, db=library)
    expected = (
        ["new", "gone"]
        if skip
        else [
            "duplicate 1 - used",
            "new",
            "duplicate 3 - used",
            "duplicate 1 - new",
            "gone",
            "duplicate 1 - Deleted-gone",
        ]
    )
    assert [library.get_prompt_by_id(pid)["name"] for pid in result.prompt_ids] == expected
    assert (result.imported, result.failed, result.skipped) == (len(expected), 0, 6 - len(expected))


@pytest.mark.parametrize("skip", [False, True])
def test_concurrent_same_base_imports_do_not_overwrite(library, skip):
    start = threading.Barrier(2, timeout=10)

    def run():
        start.wait()
        try:
            return asyncio.run(prompts.import_prompts_api(batch("shared", skip=skip), db=library))
        finally:
            library.close_connection()

    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = [workers.submit(run) for _ in range(2)]
        results = [future.result(timeout=15) for future in pending]
    assert sum(result.failed for result in results) == 0
    assert sum(result.skipped for result in results) == int(skip)
    names = {library.get_prompt_by_id(pid)["name"] for result in results for pid in result.prompt_ids}
    assert names == ({"shared"} if skip else {"shared", "duplicate 1 - shared"})


@pytest.mark.parametrize("skip", [False, True])
async def test_failed_row_does_not_reserve_a_name(library, monkeypatch, skip):
    original = library.add_prompt

    def fail_first(*args, **kwargs):
        if kwargs["details"] == "0":
            raise DatabaseError("transient")
        return original(*args, **kwargs)

    monkeypatch.setattr(library, "add_prompt", fail_first)
    result = await prompts.import_prompts_api(batch("retry", "retry", skip=skip), db=library)
    assert (result.imported, result.failed, result.skipped) == (1, 1, 0)
    assert library.get_prompt_by_id(result.prompt_ids[0])["name"] == "retry"


async def test_large_keyword_batch_bounds_lookup_pages_and_preserves_failure_order(library, monkeypatch):
    original = library.fetch_existing_prompt_ids
    pages = []
    handles = set()
    library.add_prompt("last", None, "content")

    def record(ids):
        pages.append(len(ids))
        handles.add(library.get_connection())
        if len(pages) == 2:
            raise DatabaseError("transient page failure")
        return original(ids)

    monkeypatch.setattr(library, "fetch_existing_prompt_ids", record)
    ids = list(range(2000, 0, -1))
    payload = PromptBulkKeywordsRequest(prompt_ids=ids, add_keywords=["hello"])
    result = await prompts.bulk_update_prompt_keywords(payload, db=library)
    assert result.failed_ids == ids[:-1]
    assert (result.failed, result.updated) == (1999, 1)
    assert max(pages) <= 900
    assert len(handles) == 1
    assert library.fetch_keywords_for_prompt(1) == ["hello"]


async def test_prompt_batch_limiter_caps_concurrency_without_starving_default_threadpool(library, monkeypatch):
    """Saturating prompt batches must stay within _PROMPT_BATCH_MAX_WORKERS and leave the shared pool responsive."""
    from fastapi.concurrency import run_in_threadpool

    limit = prompts._PROMPT_BATCH_MAX_WORKERS
    entered = threading.Event()
    release = threading.Event()
    active = 0
    peak = 0
    guard = threading.Lock()
    original = library.import_prompt

    def slow_import(*args, **kwargs):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
            if active >= limit:
                entered.set()
        assert release.wait(timeout=10)
        try:
            return original(*args, **kwargs)
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(library, "import_prompt", slow_import)
    tasks = [
        asyncio.create_task(prompts.import_prompts_api(batch(f"p-{idx}"), db=library))
        for idx in range(limit + 2)
    ]
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        # Unrelated work on FastAPI's default threadpool must complete while prompt batches are saturated.
        assert await asyncio.wait_for(run_in_threadpool(lambda: "responsive"), timeout=2) == "responsive"
        assert peak == limit
    finally:
        release.set()
    results = await asyncio.gather(*tasks)
    assert sum(r.imported for r in results) == limit + 2
    assert peak == limit


def test_import_prompt_validates_name_and_last_suffix_at_db_boundary(library):
    """Direct DB calls must reject blank names and negative or boolean last_suffix values."""
    from tldw_Server_API.app.core.DB_Management.Prompts_DB import InputError

    for bad_name in ("", "   "):
        with pytest.raises(InputError):
            library.import_prompt(
                name=bad_name,
                author=None,
                details="x",
                system_prompt=None,
                user_prompt=None,
                keywords=[],
                skip_duplicates=False,
            )
    for bad_suffix in (-1, -5, True):
        with pytest.raises(InputError):
            library.import_prompt(
                name="valid",
                author=None,
                details="x",
                system_prompt=None,
                user_prompt=None,
                keywords=[],
                skip_duplicates=False,
                last_suffix=bad_suffix,
            )
