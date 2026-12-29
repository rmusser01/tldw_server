"""Code moved out of ``api/v1/endpoints`` that the endpoint-scoped guards must keep scanning.

Seven guards scope themselves to the endpoints tree: the bearer-parsing ratchet, the auth-deps
import boundary, the two AuthNZ call-site guardrails, the raw-SQL ratchet, the claim-first
single-user-mode guardrail and the privilege-catalog scope sync. When a task moves
endpoint code elsewhere, it appends the destination here so the move never leaves that code
unguarded (TASK-13950.20 ruling 9). Entries are exact files, or a directory standing for its
``*.py`` files; a whole shared package is not listed because it holds code the guards were
never written for.

Each guard builds its file list with :func:`scan_files` and names a file with :func:`display`.
Import this module (not ``moved_files``) so a test can patch ``moved_files`` here.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

MOVED_OUT_OF_ENDPOINTS: tuple[str, ...] = (
    "tldw_Server_API/app/api/v1/API_Deps/prompt_access.py",
    "tldw_Server_API/app/api/v1/API_Deps/vector_store_deps.py",
    "tldw_Server_API/app/api/v1/utils/personal_collection_errors.py",
    "tldw_Server_API/app/api/v1/utils/pagination.py",
    "tldw_Server_API/app/api/v1/utils/chatops",
    "tldw_Server_API/app/api/v1/utils/chat_http_errors.py",
    "tldw_Server_API/app/api/v1/utils/chat_import_transport.py",
    "tldw_Server_API/app/api/v1/utils/embeddings_requests.py",
    "tldw_Server_API/app/api/v1/utils/in_memory_limits.py",
    "tldw_Server_API/app/api/v1/utils/kanban.py",
    "tldw_Server_API/app/api/v1/utils/media_deprecation_signals.py",
    "tldw_Server_API/app/api/v1/utils/media_input_contracts.py",
    "tldw_Server_API/app/api/v1/utils/media_navigation_policy.py",
    "tldw_Server_API/app/api/v1/utils/notes_sync_errors.py",
    "tldw_Server_API/app/api/v1/utils/prompt_studio_resource_binding.py",
    "tldw_Server_API/app/api/v1/utils/storage_helpers.py",
    "tldw_Server_API/app/api/v1/utils/workspace_chat_startup_transport.py",
    "tldw_Server_API/app/api/v1/utils/workspaces_rate_limit_policy.py",
    "tldw_Server_API/app/core/Chat/completion_admission.py",
    "tldw_Server_API/app/core/Chat/completion_errors.py",
    "tldw_Server_API/app/core/Chat/completion_execution.py",
    "tldw_Server_API/app/core/Chat/completion_macros.py",
    "tldw_Server_API/app/core/Chat/completion_persona.py",
    "tldw_Server_API/app/core/Chat/completion_preparation.py",
    "tldw_Server_API/app/core/Chat/completion_settings.py",
    "tldw_Server_API/app/core/Chat/completion_stream_response.py",
    "tldw_Server_API/app/core/Chat/conversation_scope.py",
    "tldw_Server_API/app/core/Chat/persistence_service.py",
    "tldw_Server_API/app/core/Embeddings/engine_execution.py",
    "tldw_Server_API/app/core/Embeddings/media_embeddings.py",
    "tldw_Server_API/app/core/Embeddings/provider_runtime.py",
    "tldw_Server_API/app/core/Embeddings/request_execution.py",
    "tldw_Server_API/app/core/Embeddings/request_policy.py",
    "tldw_Server_API/app/core/Persona/live_stream_dispatch.py",
    "tldw_Server_API/app/core/Persona/live_stream_events.py",
    "tldw_Server_API/app/core/Persona/live_stream_helpers.py",
    "tldw_Server_API/app/core/Persona/live_stream_state.py",
    "tldw_Server_API/app/core/Persona/live_stream_tools.py",
    "tldw_Server_API/app/core/Persona/live_stream_turn.py",
    "tldw_Server_API/app/core/Persona/live_stream_voice.py",
    "tldw_Server_API/app/core/Sandbox/default_service.py",
    "tldw_Server_API/app/core/Watchlists/output_policy.py",
    "tldw_Server_API/app/core/LLM_Calls/model_metadata.py",
    "tldw_Server_API/app/core/LLM_Calls/routing/auto_select.py",
)


def moved_files(repo_root: Path = REPO_ROOT) -> list[Path]:
    """The listed files, sorted; a stale entry raises ``FileNotFoundError`` naming it."""
    found: set[Path] = set()
    for entry in MOVED_OUT_OF_ENDPOINTS:
        path = repo_root / entry
        if path.is_dir():
            found.update(path.rglob("*.py"))
        elif path.is_file():
            found.add(path)
        else:
            raise FileNotFoundError(f"MOVED_OUT_OF_ENDPOINTS lists {entry}, which no longer exists")
    return sorted(found)


def scan_files(endpoints_root: Path) -> list[Path]:
    """Every endpoint file, then the moved files."""
    return [*sorted(endpoints_root.rglob("*.py")), *moved_files()]


def display(path: Path) -> str:
    """The repo-relative POSIX path, or ``str(path)`` outside the repo."""
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)
