"""Private, restartable configuration for the live workspace vector acceptance run."""

from __future__ import annotations

import base64
import json
import os
import secrets
import stat
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]


def _endpoint(name: str, suffix: str = "") -> str:
    """Accept only the coordinator's explicit IPv4 loopback endpoints."""
    value = os.environ[f"TLDW_VECTOR_UAT_{name}"]
    port = urlsplit(value).port
    if not port or value != f"http://127.0.0.1:{port}{suffix}":
        raise ValueError(f"Expected a loopback {name} endpoint")
    return value


def _run_dir() -> Path:
    """Fail closed before writing any settings outside a marked private run."""
    root = Path(os.environ["TLDW_VECTOR_UAT_DIR"])
    marker = root / ".vector-uat"
    if (
        not root.is_absolute()
        or root.is_symlink()
        or root.stat().st_uid != os.getuid()
        or stat.S_IMODE(root.stat().st_mode) != 0o700
        or marker.is_symlink()
        or not marker.is_file()
    ):
        raise ValueError("Expected a private vector acceptance directory")
    return root.resolve()


def _run_secrets(path: Path) -> dict[str, str]:
    """Keep signing keys stable when restarting the API or either worker."""
    names = ("JWT_SECRET_KEY", "API_KEY_PEPPER", "MCP_JWT_SECRET", "MCP_API_KEY_SALT", "SESSION_ENCRYPTION_KEY")
    if not path.exists():
        keys = {name: secrets.token_hex(32) for name in names if name != "SESSION_ENCRYPTION_KEY"}
        keys["SESSION_ENCRYPTION_KEY"] = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii")
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as handle:
            for name, value in keys.items():
                handle.write(f"{name}={value}\n")
        return keys

    if path.is_symlink() or not path.is_file() or stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise ValueError("Unsafe vector acceptance secrets file")
    keys = dict(line.split("=", 1) for line in path.read_text(encoding="ascii").splitlines())
    if set(keys) != set(names) or not all(keys.values()):
        raise ValueError("Incomplete vector acceptance secrets")
    return keys


def build_env() -> dict[str, str]:
    """Return the full child environment without loading user config or mutating the parent."""
    root = _run_dir()
    api = _endpoint("API")
    web = _endpoint("WEB")
    embed = _endpoint("EMBED", "/v1/embeddings")
    cdp = _endpoint("CDP")
    users = root / "user_databases"
    users.mkdir(mode=0o700, exist_ok=True)
    env_file = root / ".env"
    config = root / "config.txt"
    database_url = f"sqlite:///{root / 'users.db'}"
    # Both vector admission and retrieval read the comprehensive config.txt settings.
    contents = f"""[Authentication]
auth_mode = multi_user
[AuthNZ]
auth_mode = multi_user
[Database]
database_url = {database_url}
user_db_base_dir = {users}
[API-Routes]
stable_only = false
enable = workspaces,sharing,media,rag,jobs
[Redis]
redis_enabled = false
[Embeddings]
embedding_provider = local_api
embedding_model = sentence-transformers/all-MiniLM-L6-v2
embedding_api_url = {embed}
embedding_api_key =
embedding_dimension = 384
model_dir = {root / "models"}
auto_generate_on_upload = false
[RAG]
vector_store_type = chromadb
"""
    if not config.exists():
        with os.fdopen(os.open(config, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as handle:
            handle.write(contents)
    elif config.is_symlink() or config.read_text(encoding="utf-8") != contents:
        raise ValueError("Vector acceptance configuration changed during run")

    # The default file registers modules that open the checkout's own databases.
    modules = root / "mcp_modules.yaml"
    modules.write_text("modules: []\n", encoding="utf-8")

    # Inherit executable discovery and locale, never provider credentials, proxies or test flags.
    inherit = ("PATH", "VIRTUAL_ENV", "LANG", "LC_ALL", "LC_CTYPE", "TZ")
    return {
        **{name: os.environ[name] for name in inherit if name in os.environ},
        **_run_secrets(env_file),
        "TLDW_VECTOR_UAT_DIR": str(root),
        "TLDW_VECTOR_UAT_API": api,
        "TLDW_VECTOR_UAT_WEB": web,
        "TLDW_VECTOR_UAT_EMBED": embed,
        "TLDW_VECTOR_UAT_CDP": cdp,
        "PYTHONPATH": os.pathsep.join(
            str(ROOT / source) for source in ("packages/tldw_profile_core/src", ".", "apps/mcp-unified/src")
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": str(root),
        "HF_HOME": str(root / "huggingface"),
        "MPLCONFIGDIR": str(root / "matplotlib"),
        "TMPDIR": str(root),
        "XDG_CACHE_HOME": str(root / "cache"),
        "XDG_CONFIG_HOME": str(root / "settings"),
        "XDG_DATA_HOME": str(root / "data"),
        "TLDW_CONFIG_FILE": str(config),
        "TLDW_CONFIG_PATH": str(config),
        "TLDW_CONFIG_DIR": str(root),
        "TLDW_ENV_FILE": str(env_file),
        "TLDW_ENV_FILE_EXCLUSIVE": "true",
        "AUTH_MODE": "multi_user",
        "APP_MODE": "multi",
        "PROFILE": "multi-user-sqlite",
        "DATABASE_URL": database_url,
        "USER_DB_BASE_DIR": str(users),
        "TLDW_CONTENT_SQLITE_PATH": str(root / "content.db"),
        "TLDW_DB_BACKUP_PATH": str(root / "backups"),
        "FILE_STORAGE_PATH": str(root / "files"),
        "AUDIT_SHARED_DB_PATH": str(root / "audit.db"),
        "CIRCUIT_BREAKER_REGISTRY_DB_PATH": str(root / "circuits.db"),
        "JOBS_DB_PATH": str(root / "jobs.db"),
        # Everything below otherwise defaults to a path in the checkout.
        "SCHEDULER_DATABASE_URL": f"sqlite:///{root / 'scheduler.db'}",
        "SCHEDULER_BASE_PATH": str(root / "scheduler"),
        "MCP_MODULES_CONFIG": str(modules),
        "MONITORING_ALERTS_DB": str(root / "monitoring_alerts.db"),
        # Without the allowed directory, the file setting is refused in favor of the default.
        "MONITORING_NOTIFY_ALLOWED_DIRS": str(root),
        "MONITORING_NOTIFY_FILE": str(root / "monitoring_notifications.log"),
        "MODERATION_REVIEW_DB_PATH": str(root / "moderation_review.db"),
        "MODERATION_USER_OVERRIDES_FILE": str(root / "moderation_user_overrides.json"),
        "MODERATION_RUNTIME_OVERRIDES_FILE": str(root / "moderation_runtime_overrides.json"),
        "SYSTEM_OPS_STORE_PATH": str(root / "system_ops.json"),
        "SYSTEM_LOG_FILE_PATH": str(root / "system_logs.jsonl"),
        "SECURITY_ALERT_FILE_PATH": str(root / "security_alerts.log"),
        "ACP_AUDIT_DB_PATH": str(root / "acp_audit.db"),
        "ACP_SESSIONS_DB_PATH": str(root / "acp_sessions.db"),
        "JOBS_AUDIT_DB_PATH": str(root / "jobs_audit.db"),
        "JOBS_WEBHOOKS_CURSOR_PATH": str(root / "jobs_webhooks_cursor.txt"),
        "RAG_SEMANTIC_CACHE_DIR": str(root / "semantic_cache"),
        "MEDIA_STORAGE_PATH": str(root / "media_storage"),
        "WORKFLOWS_ARTIFACTS_DIR": str(root / "artifacts"),
        "TLDW_CONFIG_PROFILES_FILE": str(root / "config_profiles.json"),
        "EMAIL_MOCK_FILE_PATH": str(root / "mock_emails"),
        "CODEGRAPH_INDEX_BASE_DIR": str(root / "codegraph"),
        "SANDBOX_SNAPSHOT_PATH": str(root / "sandbox_snapshots"),
        "WATCHLIST_TEMPLATE_DIR": str(root / "watchlist_templates"),
        "EMBEDDINGS_STORAGE_ALLOWLIST_ROOT": str(root / "models"),
        "EMBEDDINGS_MODEL_STORAGE_DIR": str(root / "models"),
        # This sink only accepts paths under Databases/observability, so turn it off.
        "RAG_PAYLOAD_EXEMPLAR_SAMPLING": "0",
        "TLDW_WORKERS_SIDECAR_MODE": "1",
        "MEDIA_INGEST_JOBS_WORKER_ENABLED": "0",
        "SHARED_WORKSPACE_CLONE_JOBS_WORKER_ENABLED": "0",
        "SHARED_WORKSPACE_CLONE_VECTOR_RETRIEVAL_CONFIGURED": "1",
        "WORKSPACE_VECTOR_INDEX_ENABLED": "1",
        "JOBS_ALLOWED_QUEUES_MEDIA_INGEST": "workspace-vector-v1-default",
        "ALLOWED_ORIGINS": json.dumps([web]),
        "CORS_ALLOW_CREDENTIALS": "true",
        "REDIS_ENABLED": "false",
        "RG_BACKEND": "memory",
        "CHROMADB_FORCE_STUB": "0",
        "ANONYMIZED_TELEMETRY": "false",
        "HF_HUB_OFFLINE": "1",
        "TLDW_SETUP_SKIP_DOWNLOADS": "1",
        "SYSTEM_LOG_FILE_ENABLED": "false",
        "LOG_LEVEL": "ERROR",
        "LOGURU_LEVEL": "ERROR",
        "LOGURU_DIAGNOSE": "NO",
    }


def commands() -> dict[str, list[str]]:
    """Return repository-root argv for the coordinator; no subprocesses are started here."""
    port = urlsplit(_endpoint("API")).port
    return {
        "api": [
            sys.executable,
            "-m",
            "uvicorn",
            "tldw_Server_API.app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-access-log",
        ],
        "ingest": [sys.executable, "-m", "tldw_Server_API.app.services.media_ingest_jobs_worker"],
        "clone": [sys.executable, "-m", "tldw_Server_API.app.core.Sharing.shared_workspace_clone_jobs_worker"],
    }
