"""
Startup PostgreSQL RLS helpers extracted from the application lifespan.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Callable


@contextmanager
def _startup_install_lock(backend: Any) -> Iterator[None]:
    """Keep concurrent schema probes out of the policy installers' DDL window."""
    if getattr(getattr(backend, "backend_type", None), "name", None) != "POSTGRESQL":
        yield
        return

    # Each installer commits its own transactions. Use a dedicated, non-pooled
    # session so those commits cannot release the lock or exhaust a small pool.
    with backend.connect() as guard, guard.transaction():
        guard.execute("SELECT pg_advisory_xact_lock(hashtextextended('tldw.startup.content_rls', 0))")
        yield


def run_pg_rls_auto_ensure(
    backend: Any,
    *,
    ensure_prompt_studio_rls: Callable[[Any], bool],
    ensure_chacha_rls: Callable[[Any], bool],
    logger_obj: Any,
) -> tuple[bool, bool]:
    """Apply both PostgreSQL RLS installers and log the combined result."""
    with _startup_install_lock(backend):
        prompt_ok = ensure_prompt_studio_rls(backend)
        chacha_ok = ensure_chacha_rls(backend)
    logger_obj.info(
        "PG RLS ensure invoked (prompt_studio_applied={}, chacha_applied={})",
        prompt_ok,
        chacha_ok,
    )
    return prompt_ok, chacha_ok
