"""Shared builders/helpers for the perf-remediation benchmark scripts (TASK-13512).

Everything the four benchmark scripts under this package share lives here so
later batches' post-fix runs rebuild the exact same fixtures:

- ``env_iterations`` / ``median`` / ``emit_result`` — small harness helpers.
  ``PERF_BENCH_ITERS`` overrides each benchmark's iteration count (smoke tests
  run with ``PERF_BENCH_ITERS=1``).
- ``quiet_app_logging`` — disables loguru for the app package only (the
  ChaChaNotes code path logs every SQL statement at DEBUG; leaving that on
  would dominate the timings). Handlers are untouched and the previous
  enabled-state is restored on exit.
- ``make_api_key_pair`` — generates one ``tldw_...`` key plus its stored
  PBKDF2-HMAC-SHA256 KDF hash via the AuthNZ ``APIKeyManager`` helpers
  (210k iterations, the production default).
- ``build_chachanotes_conversation`` — temp ``CharactersRAGDB`` with one
  character, one conversation, and N messages that each have a
  ``message_metadata`` row.
- ``assemble_chat_history_per_message`` — the *current* per-message loop
  shape used by the chat-history assembly hot path (one list query plus one
  metadata query per message). Benchmarks measure this; post-fix batches
  must keep calling this same function so numbers stay comparable.
- ``build_empty_job_manager`` — ``JobManager`` on a fresh temp SQLite DB with
  an empty queue (the "empty tick" is what gets measured).
- ``resolve_flashrank_model_dir`` / ``flashrank_cache_is_complete`` — the
  offline guard for the optional flashrank reranker sample: flashrank weights
  are only touched when a complete local bundle exists (no network).

All builders run offline: no network, no Docker, no GPU.
"""

from __future__ import annotations

import contextlib
import json
import os
import statistics
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from loguru import logger

_PERF_BENCH_ITERS_ENV = "PERF_BENCH_ITERS"


def env_iterations(default: int) -> int:
    """Return the iteration count for a benchmark.

    Reads ``PERF_BENCH_ITERS`` from the environment so smoke tests can run
    with tiny iteration counts (``PERF_BENCH_ITERS=1``). Falls back to
    ``default`` when unset. Values below 1 are clamped to 1; non-integer
    values raise ``ValueError`` (a typo'd override should fail loudly).
    """
    raw = os.getenv(_PERF_BENCH_ITERS_ENV)
    if raw is None or not raw.strip():
        return max(1, default)
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{_PERF_BENCH_ITERS_ENV} must be an integer, got {raw!r}"
        ) from exc
    return max(1, value)


def median(values: list[float]) -> float:
    """Return the median of ``values`` (baselines record median of 3 runs)."""
    return float(statistics.median(values))


def emit_result(result: dict[str, Any]) -> None:
    """Print exactly one JSON line to stdout — the benchmark CLI contract."""
    print(json.dumps(result))


@contextlib.contextmanager
def quiet_app_logging() -> Iterator[None]:
    """Disable app-package loguru logging inside the block.

    ``logger.disable`` is package-scoped and reversible, unlike
    ``logger.remove()`` which would drop every handler globally (including
    any a test runner installed). DEBUG-level per-statement logging from the
    database layer would otherwise dominate the measured hot paths.
    """
    logger.disable("tldw_Server_API")
    try:
        yield
    finally:
        logger.enable("tldw_Server_API")


def make_api_key_pair() -> tuple[str, str]:
    """Generate one ``tldw_...`` API key and its stored KDF hash.

    Uses the AuthNZ ``APIKeyManager`` helpers (``generate_api_key`` →
    ``generate_api_key_id`` / ``generate_api_key_secret`` / ``format_api_key``
    / ``kdf_hash_api_key``), so the key material and the 210k-iteration
    PBKDF2-HMAC-SHA256 encoded hash match exactly what the auth path stores.

    Returns:
        Tuple of ``(full_key, stored_kdf_hash)``.
    """
    # get_settings() requires a key in single-user mode; the tests root
    # conftest performs the same guarded defaulting. Never a real secret.
    os.environ.setdefault("AUTH_MODE", "single_user")
    os.environ.setdefault("SINGLE_USER_API_KEY", "perf-bench-placeholder-key")

    from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager

    full_key, key_hash, _key_id = APIKeyManager().generate_api_key()
    return full_key, key_hash


def build_chachanotes_conversation(
    db_dir: Path,
    message_count: int,
    *,
    client_id: str = "perf-bench",
    db_filename: str = "chacha_bench.sqlite",
) -> tuple[Any, str, list[str]]:
    """Build a temp ``CharactersRAGDB`` with 1 conversation x N messages.

    Mirrors the construction pattern of ``tests/ChaChaNotesDB`` (temp path,
    explicit ``client_id``). Every message also gets a ``message_metadata``
    row so the per-message metadata reads in the measured loop return rows,
    matching the steady-state chat-history assembly shape.

    Returns:
        Tuple of ``(db, conversation_id, message_ids)``. Caller owns cleanup
        via ``db.close_all_connections()``.
    """
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(db_dir / db_filename, client_id=client_id)
    character_id = db.add_character_card({"name": "Perf Bench Character"})
    conversation_id = db.add_conversation(
        {"character_id": character_id, "title": "Perf Bench Conversation"}
    )
    message_ids: list[str] = []
    for index in range(message_count):
        message_id = db.add_message(
            {
                "conversation_id": conversation_id,
                "sender": "user" if index % 2 == 0 else "assistant",
                "content": f"perf bench message {index}",
            }
        )
        db.add_message_metadata(message_id, tool_calls=None, extra={"index": index})
        message_ids.append(message_id)
    return db, conversation_id, message_ids


def assemble_chat_history_per_message(db: Any, conversation_id: str) -> int:
    """Run the chat-history assembly hot-path shape under measurement.

    Mirrors ``chat_service`` history assembly: one
    ``get_messages_for_conversation`` call plus ONE batched
    ``get_message_metadata_map`` call (TASK-13514 Stage 1 replaced the
    per-message ``get_message_metadata`` loop; pre-fix baseline was 602
    statements per 100-message load incl. 100 DDL). Benchmark runs keep
    calling this exact function so statement counts stay comparable.

    Returns:
        Number of messages assembled.
    """
    messages = db.get_messages_for_conversation(conversation_id, limit=1000)
    message_ids = [message["id"] for message in messages if message.get("id")]
    if message_ids:
        db.get_message_metadata_map(message_ids)
    return len(messages)


def build_empty_job_manager(db_dir: Path) -> Any:
    """Build a ``JobManager`` on a fresh temp SQLite DB with an empty queue.

    Follows the ``tests/Jobs`` construction pattern (``JobManager(db_path=...)``
    which ensures the schema). No jobs are enqueued — the "empty tick" of
    ``acquire_next_job`` is what the benchmark measures.
    """
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    manager = JobManager(db_path=db_dir / "jobs_bench.sqlite")
    # App shutdown flips the process-wide acquire gate; a benchmark process
    # must never inherit that state.
    JobManager.set_acquire_gate(False)
    return manager


def resolve_flashrank_model_dir() -> tuple[str, Path]:
    """Resolve the flashrank model name and local model dir.

    Uses the same env/config resolution as ``FlashRankReranker`` so the
    benchmark's guard agrees with what production would load.
    """
    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
        _load_flashrank_defaults_from_config,
        _resolve_flashrank_cache_dir,
    )

    model_name, configured_cache = _load_flashrank_defaults_from_config()
    return model_name, Path(_resolve_flashrank_cache_dir(configured_cache)) / model_name


def flashrank_cache_is_complete(model_dir: Path) -> bool:
    """Return True when a complete local flashrank bundle exists.

    Offline guard: the benchmark only instantiates the flashrank reranker
    when weights are already cached locally (model dir present with a
    ``config.json`` and at least one ``.onnx`` file), so a cold machine skips
    the sample instead of attempting a download.
    """
    return (
        model_dir.is_dir()
        and (model_dir / "config.json").is_file()
        and any(model_dir.glob("*.onnx"))
    )


def fresh_temp_dir() -> contextlib.AbstractContextManager[str]:
    """Temp dir for benchmark fixtures (auto-removed on exit)."""
    return tempfile.TemporaryDirectory(prefix="tldw_perf_bench_")
