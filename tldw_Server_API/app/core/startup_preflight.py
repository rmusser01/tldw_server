"""Startup preflight validation module.

Runs quick environmental/OS-level checks before the application starts heavy
initialization (database setup, model loading, etc.).  Each check returns a
small dict with ``name``, ``status`` ("ok" / "warn" / "fail"), and an optional
``message``.  Results are aggregated into a :class:`PreflightResult` dataclass.

When the environment variable ``TLDW_PREFLIGHT_STRICT`` is set to a truthy
value (``true``, ``1``, ``yes``), any *failed* check will raise a
``RuntimeError`` to abort startup.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.config_sections.database import database_url_env


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PreflightResult:
    """Aggregated results from all preflight checks."""

    checks: list[dict[str, Any]] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        """Return ``True`` if no check has status ``'fail'``."""
        return all(c.get("status") != "fail" for c in self.checks)

    @property
    def failures(self) -> list[str]:
        """Return ``'name: message'`` strings for every failed check."""
        return [
            f"{c['name']}: {c.get('message', '')}"
            for c in self.checks
            if c.get("status") == "fail"
        ]

    @property
    def warnings(self) -> list[str]:
        """Return ``'name: message'`` strings for every warning check."""
        return [
            f"{c['name']}: {c.get('message', '')}"
            for c in self.checks
            if c.get("status") == "warn"
        ]


# ---------------------------------------------------------------------------
# Individual check functions
# ---------------------------------------------------------------------------

def check_ffmpeg_available() -> dict[str, Any]:
    """Check whether ``ffmpeg`` is on ``$PATH``."""
    name = "ffmpeg_available"
    path = shutil.which("ffmpeg")
    if path:
        return {"name": name, "status": "ok", "message": f"found at {path}"}
    return {"name": name, "status": "fail", "message": "ffmpeg not found on $PATH"}


def _database_directories() -> tuple[Path, ...]:
    """Resolve local content and AuthNZ storage independently, without opening a pool."""
    from urllib.parse import urlparse

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, _apply_single_user_fallback
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.AuthNZ.startup_integrity import _resolve_authnz_sqlite_path
    from tldw_Server_API.app.core.config import config_without_storage_initialization, load_comprehensive_config
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.content_backend import load_content_db_settings
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    with config_without_storage_initialization():
        roots = []
        content = load_content_db_settings(load_comprehensive_config())
        if content.backend_type == BackendType.SQLITE:
            roots.append(DatabasePaths.resolve_user_db_base_dir())
        settings = get_settings()
        effective_url = _apply_single_user_fallback(
            settings.DATABASE_URL,
            auth_mode=settings.AUTH_MODE,
        )
        parsed = urlparse(str(effective_url or ""))
        parsed_scheme = (parsed.scheme or "").lower()
        is_sqlite_url = (
            not parsed_scheme
            or parsed_scheme.startswith("sqlite")
            or (parsed_scheme == "file" and not parsed.netloc)
        )
        if is_sqlite_url and DatabasePool(settings).backend_type == "sqlite":
            path = _resolve_authnz_sqlite_path(database_url=settings.DATABASE_URL, auth_mode=settings.AUTH_MODE)
            if path is not None and path.parent not in roots:
                roots.append(path.parent)
    return tuple(roots)


def check_disk_space(min_mb: int = 500, path: str | None = None) -> dict[str, Any]:
    """Check each configured local volume, or just the explicit probe path."""
    roots = (Path(path),) if path is not None else _database_directories()
    messages = []
    status = "ok"
    for root in roots:
        try:
            # Before the first boot, the closest existing parent owns the new directory.
            probe = root
            while not probe.exists() and probe.parent != probe:
                probe = probe.parent
            free_mb = shutil.disk_usage(probe).free // (1024 * 1024)
            if free_mb < min_mb:
                status = "warn"
                messages.append(f"{root} has only {free_mb} MB free (minimum recommended: {min_mb} MB)")
            else:
                messages.append(f"{root} has {free_mb} MB free")
        except OSError as exc:
            status = "warn"
            messages.append(f"Cannot check free space at {root} ({type(exc).__name__})")
    return {"name": "disk_space", "status": status, "message": "; ".join(messages) or "No local database"}


def check_database_directories(base_dir: str | Path | None = None) -> dict[str, Any]:
    """Create and verify the actual SQLite directories, leaving no probe files."""
    roots = (Path(base_dir),) if base_dir is not None else _database_directories()
    failures = []
    for root in roots:
        raw_path: str | None = None
        try:
            root.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=root, prefix=".preflight-", delete=False) as probe:
                raw_path = probe.name
                probe.write(b"1")
                probe.flush()
        except OSError as exc:
            failures.append(f"Cannot write to {root} ({type(exc).__name__})")
        finally:
            if raw_path is not None:
                try:
                    os.unlink(raw_path)
                except OSError:
                    pass
    return {
        "name": "database_directories",
        "status": "fail" if failures else "ok",
        "message": "; ".join(failures or map(str, roots)) or "No local database",
    }


def check_python_dependencies() -> dict[str, Any]:
    """Verify that critical Python packages are importable."""
    name = "python_dependencies"
    required = ["fastapi", "uvicorn", "pydantic", "loguru", "chromadb"]
    missing: list[str] = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        return {
            "name": name,
            "status": "fail",
            "message": f"missing packages: {', '.join(missing)}",
        }
    return {"name": name, "status": "ok"}


def check_database_connectivity() -> dict[str, Any]:
    """Attempt a basic TCP connection test for Postgres DATABASE_URLs.

    This only verifies network reachability, not authentication or schema.
    """
    name = "database_connectivity"
    db_url = database_url_env() or ""
    if not db_url.startswith(("postgresql", "postgres")):
        return {"name": name, "status": "ok", "message": "SQLite (no remote check needed)"}
    try:
        import socket
        from urllib.parse import urlparse
        parsed = urlparse(db_url)
        host = parsed.hostname or "localhost"
        port = parsed.port or 5432
        sock = socket.create_connection((host, port), timeout=5)
        sock.close()
        return {
            "name": name,
            "status": "ok",
            "message": f"Postgres TCP reachable at {host}:{port} (auth not verified)",
        }
    except OSError as exc:
        return {
            "name": name,
            "status": "fail",
            "message": f"Cannot reach Postgres at {host}:{port}: {exc}",
        }
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "status": "warn", "message": f"Could not parse DATABASE_URL: {exc}"}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("true", "1", "yes")


def run_preflight_checks() -> PreflightResult:
    """Execute all preflight checks and return aggregated results.

    In strict mode (``TLDW_PREFLIGHT_STRICT=true``), raises ``RuntimeError``
    if any check fails.
    """
    result = PreflightResult()

    for check_fn in (
        check_ffmpeg_available,
        check_database_directories,
        check_disk_space,
        check_python_dependencies,
        check_database_connectivity,
    ):
        try:
            result.checks.append(check_fn())
        except Exception as exc:  # noqa: BLE001
            result.checks.append({
                "name": check_fn.__name__,
                "status": "fail",
                "message": f"unexpected error ({type(exc).__name__})",
            })

    # Log individual results
    for check in result.checks:
        status = check.get("status", "unknown")
        msg = check.get("message", "")
        log_line = f"Preflight [{check['name']}]: {status}" + (f" - {msg}" if msg else "")
        if status == "fail":
            logger.error(log_line)
        elif status == "warn":
            logger.warning(log_line)
        else:
            logger.info(log_line)

    # Strict mode
    if _is_truthy(os.environ.get("TLDW_PREFLIGHT_STRICT")) and not result.all_passed:
        raise RuntimeError(
            f"Preflight checks failed in strict mode: {'; '.join(result.failures)}"
        )

    return result
