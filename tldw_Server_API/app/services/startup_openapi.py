"""Prepare the always-served API schema before startup admits requests."""

from __future__ import annotations

import asyncio
import gc
import sys
import threading

from fastapi import FastAPI

from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker

_schema_gc_lock = threading.Lock()


def _can_freeze_heap() -> bool:
    """Leave collection to the host if it has disabled or frozen the collector."""
    if sys.implementation.name != "cpython" or not gc.isenabled():
        return False
    if not gc.get_freeze_count():
        return True
    # CPython can put immortal objects in the permanent generation itself.
    # An explicit host freeze also moves the sys module there. Never thaw
    # a pre-fork server's heap or assume ownership if we cannot see sys.
    try:
        return any(obj is sys for obj in gc.get_objects(2))
    except (PermissionError, RuntimeError):
        # An audit hook may prohibit heap inspection.
        return False


def _build_large_schema(app: FastAPI) -> None:
    """Exclude preexisting objects from cycles scanned during the full API build.

    A worker thread alone cannot protect the loop from stop-the-world collections
    during model discovery and encoding. Freeze only the existing heap. New
    objects remain collectible and the regular thresholds stay in effect.
    """
    with _schema_gc_lock:
        if app.openapi_schema:
            return
        if not _can_freeze_heap():
            app.openapi()
            return
        gc.freeze()
        try:
            app.openapi()
        finally:
            gc.unfreeze()


async def warm_openapi_schema(app: FastAPI, *, large_schema: bool = False) -> None:
    """Populate the existing cache off-loop and drain admitted work on cancellation."""
    if app.openapi_schema:
        return
    if large_schema:
        await await_owned_worker(asyncio.to_thread(_build_large_schema, app))
    else:
        await await_owned_worker(asyncio.to_thread(app.openapi))
