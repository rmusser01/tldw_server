# db_path_utils.py
"""
Centralized database path management utilities.
Ensures consistent database file locations across the application.
"""

import contextlib
import hashlib
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Callable, Optional, Union

from loguru import logger

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.config_sections.auth import load_auth_config
from tldw_Server_API.app.core.config_sections.database import file_storage_path_env
from tldw_Server_API.app.core.DB_Management.media_db.constants import (
    MEDIA_DB_FILENAME,
)
from tldw_Server_API.app.core.exceptions import (
    InvalidStoragePathError,
    StoragePathValidationError,
    StorageUnavailableError,
)
from tldw_Server_API.app.core.testing import is_test_context
from tldw_Server_API.app.core.Utils.path_utils import safe_join
from tldw_Server_API.app.core.Utils.Utils import get_project_root

UserId = Union[int, str]
_SAFE_TEST_USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SAFE_OUTPUT_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_TEST_FALLBACK_RUN_TAG = uuid.uuid4().hex[:8]


def _get_test_fallback_run_tag() -> str:
    explicit_tag = str(os.getenv("TLDW_TEST_RUN_ID") or "").strip()
    if explicit_tag:
        return explicit_tag

    worker_tag = str(os.getenv("PYTEST_XDIST_WORKER") or "").strip() or "default"
    return f"{worker_tag}-{_TEST_FALLBACK_RUN_TAG}"


def _normalize_user_id(user_id: UserId) -> str:
    raw = str(user_id).strip()
    if not raw:
        raise ValueError("user_id must not be empty for filesystem path")
    if raw.isdigit():
        if int(raw) < 1:
            raise ValueError(f"user_id must be a positive integer for filesystem path: {user_id!r}")
        return raw
    if is_test_context():
        if (
            _SAFE_TEST_USER_ID_RE.fullmatch(raw)
            and raw[0].isalnum()
            and raw[-1].isalnum()
        ):
            return raw
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"user_{digest}"
    raise ValueError(f"Invalid user_id for filesystem path: {user_id!r}")


def _get_auth_mode() -> str:
    return str(load_auth_config().mode).strip().lower() or "single_user"


def _is_single_user_mode() -> bool:
    return _get_auth_mode() == "single_user"


def _resolve_user_id_for_storage(user_id: Optional[UserId]) -> str:
    if user_id is None:
        if _is_single_user_mode():
            return _normalize_user_id(DatabasePaths.get_single_user_id())
        raise ValueError("user_id is required in multi-user mode")
    raw = str(user_id).strip()
    if not raw:
        if _is_single_user_mode():
            return _normalize_user_id(DatabasePaths.get_single_user_id())
        raise ValueError("user_id is required in multi-user mode")
    return _normalize_user_id(raw)


def _normalize_user_db_base_dir(raw_path: Path) -> Path:
    try:
        candidate = raw_path.expanduser()
    except Exception:
        candidate = raw_path

    if not candidate.is_absolute():
        project_root = Path(get_project_root()).resolve()
        candidate = (project_root / candidate).resolve()
        try:
            candidate.relative_to(project_root)
        except ValueError as exc:
            raise InvalidStoragePathError("invalid_path") from exc
    else:
        candidate = candidate.resolve()
    return candidate


def _ensure_dir(path: Path, *, label: str) -> bool:
    try:
        # lgtm[py/path-injection] callers pass paths normalized to trusted project/user database roots.
        path.mkdir(parents=True, exist_ok=False)
        return True
    except FileExistsError as e:
        # lgtm[py/path-injection] callers pass paths normalized to trusted project/user database roots.
        if path.is_symlink():
            logger.error(f"Refusing to use symlinked {label} directory {path}")
            raise StorageUnavailableError(f"Failed to create {label} directory") from e
        # lgtm[py/path-injection] callers pass paths normalized to trusted project/user database roots.
        if path.is_dir():
            return False
        logger.error(f"Failed to create {label} directory {path}: {e}")
        raise StorageUnavailableError(f"Failed to create {label} directory") from e
    except OSError as e:
        logger.error(f"Failed to create {label} directory {path}: {e}")
        raise StorageUnavailableError(f"Failed to create {label} directory") from e


def _normalize_trusted_root(root: str | Path, *, project_root: Path) -> list[Path]:
    try:
        candidate = Path(root).expanduser()
    except Exception:
        return []

    if candidate.is_absolute():
        lexical_root = Path(os.path.abspath(str(candidate)))
    else:
        lexical_root = Path(os.path.abspath(str(project_root / candidate)))

    roots = [lexical_root]
    try:
        resolved_root = lexical_root.resolve(strict=False)
    except Exception:
        resolved_root = lexical_root
    if resolved_root not in roots:
        roots.append(resolved_root)
    return roots


def _iter_trusted_database_roots(
    *,
    extra_roots: Optional[list[Path]] = None,
) -> list[Path]:
    project_root = Path(get_project_root()).resolve()
    trusted_roots: list[Path] = []

    trusted_roots.extend(_normalize_trusted_root(project_root, project_root=project_root))

    try:
        user_db_base_dir = DatabasePaths.get_user_db_base_dir(allow_legacy_alias=True)
    except Exception as exc:
        logger.debug("Skipping user database trusted root discovery: {}", exc)
    else:
        trusted_roots.extend(_normalize_trusted_root(user_db_base_dir, project_root=project_root))

    if extra_roots:
        for root in extra_roots:
            normalized_roots = _normalize_trusted_root(root, project_root=project_root)
            if not normalized_roots:
                logger.debug("Skipping invalid trusted root {}", root)
                continue
            trusted_roots.extend(normalized_roots)

    if is_test_context():
        trusted_roots.extend(_normalize_trusted_root(tempfile.gettempdir(), project_root=project_root))
        trusted_roots.extend(_normalize_trusted_root(Path.cwd(), project_root=project_root))

    unique_roots: list[Path] = []
    for root in trusted_roots:
        if root not in unique_roots:
            unique_roots.append(root)
    return unique_roots


def _path_is_within_root(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False


def _path_is_within_trusted_roots(candidate: Path, trusted_roots: list[Path]) -> bool:
    return any(_path_is_within_root(candidate, root) for root in trusted_roots)


def _resolve_real_path_within_trusted_roots(
    candidate_path: str | Path,
    trusted_roots: list[Path],
) -> Path:
    candidate_real = os.path.realpath(str(candidate_path))
    for root in trusted_roots:
        root_real = os.path.realpath(str(root))
        try:
            if os.path.commonpath([root_real, candidate_real]) == root_real:
                return Path(candidate_real)
        except ValueError:
            continue
    raise InvalidStoragePathError("invalid_path")


def resolve_trusted_database_path(
    db_path: str | Path,
    *,
    label: str = "database",
    extra_roots: Optional[list[Path]] = None,
) -> Path:
    """Resolve a database path and require containment within trusted roots."""
    raw_path = str(db_path or "").strip()
    if not raw_path:
        raise InvalidStoragePathError("invalid_path")

    project_root = Path(get_project_root()).resolve()
    trusted_roots = _iter_trusted_database_roots(extra_roots=extra_roots)

    try:
        expanded_path = os.path.expanduser(raw_path)
    except Exception as exc:
        raise InvalidStoragePathError("invalid_path") from exc
    if raw_path.startswith("~") and (
        expanded_path == raw_path or expanded_path.startswith("~")
    ):
        raise InvalidStoragePathError("invalid_path")

    if os.path.isabs(expanded_path):
        try:
            return _resolve_real_path_within_trusted_roots(expanded_path, trusted_roots)
        except Exception as exc:
            normalized_absolute = os.path.normpath(expanded_path)
            logger.warning("Rejected {} path outside trusted roots: {}", label, normalized_absolute)
            raise InvalidStoragePathError("invalid_path") from exc

    safe_candidate = safe_join(str(project_root), expanded_path)
    if safe_candidate is not None:
        return Path(safe_candidate)

    logger.warning("Rejected {} path outside trusted roots: {}", label, expanded_path)
    raise InvalidStoragePathError("invalid_path")


def _get_trusted_database_parent_dir(
    resolved_db_path: Path,
    *,
    extra_roots: Optional[list[Path]] = None,
) -> Path:
    trusted_roots = _iter_trusted_database_roots(extra_roots=extra_roots)
    return _resolve_real_path_within_trusted_roots(resolved_db_path.parent, trusted_roots)


def ensure_trusted_database_parent_dir(
    db_path: str | Path,
    *,
    label: str = "database",
    extra_roots: Optional[list[Path]] = None,
) -> Path:
    """Resolve a trusted database path and create its parent directory safely."""
    resolved_db_path = resolve_trusted_database_path(db_path, label=label, extra_roots=extra_roots)
    parent_dir = _get_trusted_database_parent_dir(resolved_db_path, extra_roots=extra_roots)
    _ensure_dir(parent_dir, label=f"{label} parent")
    return resolved_db_path


def require_trusted_database_parent_exists(
    db_path: str | Path,
    *,
    label: str = "database",
    extra_roots: Optional[list[Path]] = None,
    missing_parent_message: str | None = None,
) -> Path:
    """Resolve a trusted database path and require its parent directory to exist."""
    resolved_db_path = resolve_trusted_database_path(db_path, label=label, extra_roots=extra_roots)
    trusted_roots = _iter_trusted_database_roots(extra_roots=extra_roots)
    parent_dir = os.path.realpath(str(resolved_db_path.parent))
    parent_is_trusted = False
    for root in trusted_roots:
        root_real = os.path.realpath(str(root))
        try:
            if os.path.commonpath([root_real, parent_dir]) == root_real:
                parent_is_trusted = True
                break
        except ValueError:
            continue
    if not parent_is_trusted:
        raise InvalidStoragePathError("invalid_path")
    if not os.path.isdir(parent_dir):
        raise ValueError(missing_parent_message or f"{label} parent directory must already exist")
    return resolved_db_path


def _build_user_dir(base_path: Path, user_id: Optional[UserId]) -> tuple[Path, bool]:
    safe_user_id = _resolve_user_id_for_storage(user_id)
    joined_user_dir = safe_join(
        str(base_path),
        safe_user_id,
        error_factory=lambda _exc: ValueError("Computed user directory escapes base path"),
    )
    user_dir = Path(joined_user_dir)
    try:
        user_dir.relative_to(base_path)
    except ValueError as exc:
        raise ValueError(f"Computed user directory escapes base path: {user_dir!r}") from exc
    created = _ensure_dir(user_dir, label="user")
    return user_dir, created


def normalize_output_storage_filename(
    storage_path: str | Path,
    *,
    allow_absolute: bool,
    reject_relative_with_separators: bool,
    expand_user: bool = False,
    base_resolved: Optional[Path] = None,
    check_relative_containment: bool = False,
    require_parent_base: bool = False,
    log_message: Optional[Callable[[str], None]] = None,
    log_prefix: Optional[str] = None,
) -> str:
    """Normalize and validate an output storage path, returning a safe filename."""
    def _log(message: str) -> None:
        if log_message is None:
            return
        if log_prefix:
            log_message(f"{log_prefix}: {message}")
        else:
            log_message(message)

    def _fail(message: str, exc: Optional[Exception] = None) -> None:
        _log(message)
        if exc is None:
            raise InvalidStoragePathError("invalid_path")
        raise InvalidStoragePathError("invalid_path") from exc

    storage_path_str = str(storage_path)

    if not check_relative_containment and isinstance(storage_path, str) and (
        _SAFE_OUTPUT_NAME_RE.match(storage_path)
        and os.sep not in storage_path
        and (os.altsep is None or os.altsep not in storage_path)
    ):
        return storage_path

    candidate = Path(storage_path_str)
    if expand_user:
        candidate = candidate.expanduser()

    if candidate.is_absolute():
        if not allow_absolute:
            _fail(f"absolute paths are not allowed for outputs: {candidate}")
    elif reject_relative_with_separators and (
        os.sep in storage_path_str or (os.altsep and os.altsep in storage_path_str)
    ):
        _fail("nested output paths are not allowed")

    candidate_name = candidate.name
    if not candidate_name:
        _fail(f"empty output path component from {storage_path!r}")
    if os.sep in candidate_name or (os.altsep and os.altsep in candidate_name):
        _fail(f"path separator detected in output filename: {candidate_name!r}")
    if not _SAFE_OUTPUT_NAME_RE.match(candidate_name):
        _fail(f"invalid characters in output filename: {candidate_name!r}")

    if candidate.is_absolute():
        if base_resolved is None:
            _fail("outputs base directory unavailable for absolute path validation")
        try:
            resolved = candidate.resolve(strict=False)
        except Exception as exc:
            _fail(f"invalid output path {storage_path}: {exc}", exc)
        if not resolved.is_relative_to(base_resolved):
            _fail(f"output path outside base dir: {resolved}")
        if require_parent_base and resolved.parent != base_resolved:
            _fail(f"output path outside base dir: {resolved}")
    elif check_relative_containment:
        if base_resolved is None:
            _fail("outputs base directory unavailable for path validation")
        try:
            resolved = (base_resolved / candidate_name).resolve(strict=False)
        except Exception as exc:
            _fail(f"invalid output path {storage_path}: {exc}", exc)
        if not resolved.is_relative_to(base_resolved):
            _fail(f"output path outside base dir: {resolved}")

    return candidate_name


class DatabasePaths:
    """Centralized database path management."""

    @staticmethod
    def resolve_file_storage_root() -> Path:
        """Use the same live filesystem root for original storage and native catalog reads."""
        from tldw_Server_API.app.core.config import settings as current_settings

        storage_type = getattr(current_settings, "storage_backend", "filesystem")
        if storage_type != "filesystem":
            raise ValueError(f"Unknown storage backend: {storage_type}")
        return DatabasePaths.media_storage_root()

    @staticmethod
    def media_storage_root() -> Path:
        """Locate retained originals for quota scans, including explicit profile overrides."""
        from tldw_Server_API.app.core.config import settings as current_settings

        configured = file_storage_path_env() or getattr(current_settings, "file_storage_path", None)
        root = Path(configured) if configured else DatabasePaths.get_user_db_base_dir() / "user_files"
        return root.expanduser().resolve()

    # Database file names
    MEDIA_DB_NAME = MEDIA_DB_FILENAME
    CHACHA_DB_NAME = "ChaChaNotes.db"
    PROMPTS_DB_NAME = "user_prompts_v2.sqlite"
    AUDIT_DB_NAME = "unified_audit.db"
    EVALUATIONS_DB_NAME = "evaluations.db"
    PERSONALIZATION_DB_NAME = "Personalization.db"
    GUARDIAN_DB_NAME = "Guardian.db"
    WORKFLOWS_DB_NAME = "workflows.db"
    WORKFLOWS_SCHEDULER_DB_NAME = "workflows_scheduler.db"
    RESEARCH_SESSIONS_DB_NAME = "ResearchSessions.db"
    KANBAN_DB_NAME = "Kanban.db"
    SLIDES_DB_NAME = "Slides.db"
    EXPLAINER_DB_NAME = "Explainer.db"
    VOICE_REGISTRY_DB_NAME = "voice_registry.db"
    CIRCUIT_BREAKER_REGISTRY_DB_NAME = "circuit_breaker_registry.db"

    # Subdirectories
    PROMPTS_SUBDIR = "prompts_user_dbs"
    AUDIT_SUBDIR = "audit"
    EVALUATIONS_SUBDIR = "evaluations"
    WORKFLOWS_SUBDIR = "workflows"
    PROMPT_STUDIO_SUBDIR = "prompt_studio_dbs"
    OUTPUTS_SUBDIR = "outputs"
    OUTPUTS_TEMP_SUBDIR = "outputs_tmp"
    CHROMA_SUBDIR = "chroma_storage"
    VECTOR_STORE_SUBDIR = "vector_store"
    VOICES_SUBDIR = "voices"
    REWRITE_CACHE_SUBDIR = "Rewrite_Cache"
    CHATBOOKS_SUBDIR = "chatbooks"
    CHATBOOKS_EXPORTS_SUBDIR = "exports"
    CHATBOOKS_IMPORTS_SUBDIR = "imports"
    CHATBOOKS_TEMP_SUBDIR = "temp"
    READING_IMPORTS_SUBDIR = "reading_imports"
    PERSONA_VISUALS_SUBDIR = "persona_visuals"
    VISUAL_IDENTITIES_SUBDIR = "visual_identities"
    SECTION_AUDIO_SUBDIR = "audio_studio_section_audio"

    @staticmethod
    def resolve_user_db_base_dir(*, allow_legacy_alias: bool = False) -> Path:
        """
        Resolve the configured per-user database base directory without creating it.

        This mirrors ``get_user_db_base_dir`` path selection, including isolated
        test fallbacks, for read-only checks that must not create storage.
        """
        env_user_db_base = os.getenv("USER_DB_BASE_DIR")
        settings_user_db_base = settings.get("USER_DB_BASE_DIR")
        if env_user_db_base is not None:
            env_user_db_base = env_user_db_base.strip() or None
        if isinstance(settings_user_db_base, str):
            settings_user_db_base = settings_user_db_base.strip() or None
        project_root = Path(get_project_root())
        default_base = (project_root / "Databases" / "user_databases").resolve()
        user_db_base = env_user_db_base or settings_user_db_base
        if is_test_context() and not env_user_db_base:
            try:
                candidate = Path(settings_user_db_base) if settings_user_db_base else None
                if candidate is not None:
                    candidate = candidate.expanduser()
                    if not candidate.is_absolute():
                        candidate = (project_root / candidate).resolve()
                    else:
                        candidate = candidate.resolve()
            except Exception:
                candidate = None
            if candidate is None or candidate == default_base:
                user_db_base = None
        if not user_db_base and allow_legacy_alias:
            legacy_base = os.getenv("USER_DB_BASE") or settings.get("USER_DB_BASE")
            if legacy_base:
                logger.warning(
                    "USER_DB_BASE is deprecated; use USER_DB_BASE_DIR instead. "
                    "Rewrite cache will stop honoring USER_DB_BASE in a future release."
                )
                user_db_base = legacy_base
        if not user_db_base:
            if is_test_context():
                import tempfile

                run_tag = _get_test_fallback_run_tag()
                safe_run_tag = "".join(
                    ch if ch.isalnum() or ch in "-_." else "_"
                    for ch in str(run_tag)
                )
                base_path = (
                    Path(tempfile.gettempdir()) / "tldw_user_databases_test" / safe_run_tag
                ).resolve()
                logger.warning(
                    f"USER_DB_BASE_DIR not configured in tests, using isolated fallback: {base_path}"
                )
            else:
                base_path = (project_root / "Databases" / "user_databases").resolve()
                logger.warning(f"USER_DB_BASE_DIR not configured, using fallback: {base_path}")
        else:
            base_path = _normalize_user_db_base_dir(Path(user_db_base))
        return base_path

    @staticmethod
    def get_user_db_base_dir(*, allow_legacy_alias: bool = False) -> Path:
        base_path = DatabasePaths.resolve_user_db_base_dir(
            allow_legacy_alias=allow_legacy_alias
        )
        _ensure_dir(base_path, label="user database base")
        return base_path

    @staticmethod
    def probe_user_db_storage() -> tuple[Path, bool, bool]:
        """Check the active storage directory read-only for existence and via an unbuffered write probe."""
        base = DatabasePaths.resolve_user_db_base_dir()
        if not base.is_dir():
            return base, False, False
        fd: int | None = None
        raw_path: str | None = None
        try:
            fd, raw_path = tempfile.mkstemp(dir=base, prefix=".storage-health-")
            os.write(fd, b"ok")
            fd_to_close, fd = fd, None
            os.close(fd_to_close)
        except OSError:
            return base, True, False
        finally:
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
            if raw_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(raw_path)
        return base, True, True

    @staticmethod
    def get_user_base_directory(
        user_id: Optional[UserId],
        *,
        base_dir_override: Optional[Union[str, Path]] = None,
        allow_legacy_alias: bool = False,
    ) -> Path:
        """
        Get the base directory for a specific user's databases.

        Args:
            user_id: The user's ID
            base_dir_override: Optional base directory override
            allow_legacy_alias: Whether to allow deprecated USER_DB_BASE

        Returns:
            Path to the user's database directory
        """
        if base_dir_override is not None:
            base_path = _normalize_user_db_base_dir(Path(base_dir_override))
            _ensure_dir(base_path, label="user database base")
        else:
            base_path = DatabasePaths.get_user_db_base_dir(allow_legacy_alias=allow_legacy_alias)
        user_dir, created = _build_user_dir(base_path, user_id)
        if created:
            logger.debug(f"Created user directory: {user_dir}")
        return user_dir

    @staticmethod
    def resolve_user_base_directory(
        user_id: Optional[UserId],
        *,
        base_dir_override: Optional[Union[str, Path]] = None,
        allow_legacy_alias: bool = False,
    ) -> Path:
        """Resolve a user's database directory without creating it."""
        if base_dir_override is not None:
            base_path = _normalize_user_db_base_dir(Path(base_dir_override))
        else:
            base_path = DatabasePaths.resolve_user_db_base_dir(
                allow_legacy_alias=allow_legacy_alias
            )
        safe_user_id = _resolve_user_id_for_storage(user_id)
        joined_user_dir = safe_join(
            str(base_path),
            safe_user_id,
            error_factory=lambda _exc: ValueError("Computed user directory escapes base path"),
        )
        user_dir = Path(joined_user_dir)
        try:
            user_dir.relative_to(base_path)
        except ValueError as exc:
            raise ValueError(f"Computed user directory escapes base path: {user_dir!r}") from exc
        return user_dir

    @staticmethod
    def resolve_audio_studio_section_audio_dir(user_id: UserId) -> Path:
        """Resolve an owner's private section-audio location without creating it."""
        root = DatabasePaths.resolve_user_base_directory(user_id)
        path = root / DatabasePaths.SECTION_AUDIO_SUBDIR
        if path.resolve() != root.resolve() / DatabasePaths.SECTION_AUDIO_SUBDIR:
            raise StoragePathValidationError("section_audio_storage_invalid")
        return path

    @staticmethod
    def get_media_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's media database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        return user_dir / DatabasePaths.MEDIA_DB_NAME

    @staticmethod
    def get_chacha_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's ChaChaNotes database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        return user_dir / DatabasePaths.CHACHA_DB_NAME

    @staticmethod
    def get_prompts_db_path(user_id: Optional[UserId], *, salt: Optional[str] = None) -> Path:
        """Get the path to the user's prompts database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        prompts_dir = user_dir / DatabasePaths.PROMPTS_SUBDIR

        # Ensure prompts subdirectory exists
        _ensure_dir(prompts_dir, label="prompts")

        if salt:
            safe_salt = normalize_output_storage_filename(
                salt,
                allow_absolute=False,
                reject_relative_with_separators=True,
                expand_user=False,
            )
            return prompts_dir / f"user_prompts_v2_{safe_salt}.sqlite"
        return prompts_dir / DatabasePaths.PROMPTS_DB_NAME

    @staticmethod
    def resolve_audit_db_path(user_id: Optional[UserId]) -> Path:
        """Resolve the path to the user's audit database without creating directories."""
        user_dir = DatabasePaths.resolve_user_base_directory(user_id)
        return user_dir / DatabasePaths.AUDIT_SUBDIR / DatabasePaths.AUDIT_DB_NAME

    @staticmethod
    def get_audit_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's audit database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        audit_dir = user_dir / DatabasePaths.AUDIT_SUBDIR

        # Ensure audit subdirectory exists
        _ensure_dir(audit_dir, label="audit")

        return audit_dir / DatabasePaths.AUDIT_DB_NAME

    @staticmethod
    def resolve_shared_audit_db_path() -> Path:
        """Resolve the path to the shared audit database without creating directories."""
        raw = os.getenv("AUDIT_SHARED_DB_PATH") or settings.get("AUDIT_SHARED_DB_PATH")
        if raw:
            try:
                candidate = Path(str(raw)).expanduser()
            except Exception:
                candidate = Path(str(raw))
            if not candidate.is_absolute():
                project_root = Path(get_project_root())
                candidate = (project_root / candidate).resolve()
            else:
                candidate = candidate.resolve()
        else:
            project_root = Path(get_project_root())
            candidate = (project_root / "Databases" / "audit_shared.db").resolve()
        return candidate

    @staticmethod
    def get_shared_audit_db_path() -> Path:
        """Get the path to the shared audit database."""
        candidate = DatabasePaths.resolve_shared_audit_db_path()
        _ensure_dir(candidate.parent, label="shared audit")
        return candidate

    @staticmethod
    def get_shared_circuit_breaker_db_path() -> Path:
        """Get the path to the shared circuit breaker registry database."""
        raw = (
            os.getenv("CIRCUIT_BREAKER_REGISTRY_DB_PATH")
            or settings.get("CIRCUIT_BREAKER_REGISTRY_DB_PATH")
        )
        if raw:
            try:
                candidate = Path(str(raw)).expanduser()
            except Exception:
                candidate = Path(str(raw))
            if not candidate.is_absolute():
                project_root = Path(get_project_root())
                candidate = (project_root / candidate).resolve()
            else:
                candidate = candidate.resolve()
        else:
            project_root = Path(get_project_root())
            candidate = (
                project_root
                / "Databases"
                / DatabasePaths.CIRCUIT_BREAKER_REGISTRY_DB_NAME
            ).resolve()
        _ensure_dir(candidate.parent, label="shared circuit breaker")
        return candidate

    @staticmethod
    def resolve_evaluations_db_path(user_id: UserId, *, allow_legacy_single_user: bool = False) -> Path:
        """Locate an owner's evaluation file without provisioning an unused store."""
        owner_dir = DatabasePaths.resolve_user_base_directory(user_id)
        path = owner_dir / DatabasePaths.EVALUATIONS_SUBDIR / DatabasePaths.EVALUATIONS_DB_NAME
        expected = DatabasePaths.resolve_user_db_base_dir() / _resolve_user_id_for_storage(user_id)
        if owner_dir != expected or path.resolve() != path:
            raise ValueError("Evaluation cleanup requires the owner's canonical database path")
        if allow_legacy_single_user and not path.exists():
            databases = Path(get_project_root()).resolve() / "Databases"
            legacy = databases / DatabasePaths.EVALUATIONS_DB_NAME
            if expected.parent == databases / "user_databases" and legacy.is_file() and legacy.resolve() == legacy:
                return legacy
        return path

    @staticmethod
    def get_evaluations_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's evaluations database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        eval_dir = user_dir / DatabasePaths.EVALUATIONS_SUBDIR

        # Ensure evaluations subdirectory exists
        _ensure_dir(eval_dir, label="evaluations")

        return eval_dir / DatabasePaths.EVALUATIONS_DB_NAME

    @staticmethod
    def get_personalization_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's Personalization database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        # Keep at root of user dir alongside ChaChaNotes for discoverability
        return user_dir / DatabasePaths.PERSONALIZATION_DB_NAME

    @staticmethod
    def get_guardian_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's Guardian/self-monitoring database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        return user_dir / DatabasePaths.GUARDIAN_DB_NAME

    @staticmethod
    def resolve_guardian_db_path(user_id: Optional[UserId]) -> Path:
        """Resolve the user's Guardian DB path without creating directories."""
        user_dir = DatabasePaths.resolve_user_base_directory(user_id)
        return user_dir / DatabasePaths.GUARDIAN_DB_NAME

    @staticmethod
    def get_workflows_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's workflows database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        workflows_dir = user_dir / DatabasePaths.WORKFLOWS_SUBDIR
        _ensure_dir(workflows_dir, label="workflows")
        return workflows_dir / DatabasePaths.WORKFLOWS_DB_NAME

    @staticmethod
    def get_chat_workflows_db_path(user_id: Optional[UserId]) -> Path:
        """Backward-compatible alias for the per-user workflows database path."""
        return DatabasePaths.get_workflows_db_path(user_id)

    @staticmethod
    def get_workflows_scheduler_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's workflows scheduler database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        workflows_dir = user_dir / DatabasePaths.WORKFLOWS_SUBDIR
        _ensure_dir(workflows_dir, label="workflows scheduler")
        return workflows_dir / DatabasePaths.WORKFLOWS_SCHEDULER_DB_NAME

    @staticmethod
    def resolve_workflows_scheduler_db_path(user_id: Optional[UserId]) -> Path:
        """Resolve the scheduler database path without creating directories."""
        user_dir = DatabasePaths.resolve_user_base_directory(user_id)
        return user_dir / DatabasePaths.WORKFLOWS_SUBDIR / DatabasePaths.WORKFLOWS_SCHEDULER_DB_NAME

    @staticmethod
    def get_research_sessions_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's research sessions database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        return user_dir / DatabasePaths.RESEARCH_SESSIONS_DB_NAME

    @staticmethod
    def get_kanban_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's Kanban database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        # Keep at root of user dir alongside ChaChaNotes for discoverability
        return user_dir / DatabasePaths.KANBAN_DB_NAME

    @staticmethod
    def resolve_kanban_db_path(user_id: Optional[UserId]) -> Path:
        """Resolve the Kanban store without creating its owner directory."""
        return DatabasePaths.resolve_user_base_directory(user_id) / DatabasePaths.KANBAN_DB_NAME

    @staticmethod
    def get_slides_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's Slides database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        return user_dir / DatabasePaths.SLIDES_DB_NAME

    @staticmethod
    def resolve_slides_db_path(user_id: Optional[UserId]) -> Path:
        """Resolve the user's Slides DB path without creating directories."""
        user_dir = DatabasePaths.resolve_user_base_directory(user_id)
        return user_dir / DatabasePaths.SLIDES_DB_NAME

    @staticmethod
    def get_explainer_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's Explainer database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        return user_dir / DatabasePaths.EXPLAINER_DB_NAME

    @staticmethod
    def get_prompt_studio_db_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's Prompt Studio database."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        studio_dir = user_dir / DatabasePaths.PROMPT_STUDIO_SUBDIR
        _ensure_dir(studio_dir, label="prompt studio")
        return studio_dir / "prompt_studio.db"

    @staticmethod
    def get_user_outputs_dir(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's outputs directory."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        outputs_dir = user_dir / DatabasePaths.OUTPUTS_SUBDIR
        _ensure_dir(outputs_dir, label="outputs")
        return outputs_dir

    @staticmethod
    def get_user_temp_outputs_dir(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's transient outputs directory."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        outputs_dir = user_dir / DatabasePaths.OUTPUTS_TEMP_SUBDIR
        _ensure_dir(outputs_dir, label="temp outputs")
        return outputs_dir

    @staticmethod
    def resolve_user_chroma_directory(
        user_id: UserId,
        *,
        base_dir_override: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Resolve canonical owner vector storage without provisioning anything."""
        base = (
            _normalize_user_db_base_dir(Path(base_dir_override))
            if base_dir_override is not None
            else DatabasePaths.resolve_user_db_base_dir()
        )
        expected = base / _resolve_user_id_for_storage(user_id)
        user_dir = DatabasePaths.resolve_user_base_directory(user_id, base_dir_override=base_dir_override)
        # Reject aliases rather than assigning a second owner/lock to one store.
        if user_dir != expected or expected.is_symlink():
            raise ValueError("Chroma owner directory must not be aliased")
        path = user_dir / DatabasePaths.CHROMA_SUBDIR
        if path.is_symlink():
            raise ValueError("Chroma storage root must not be a symlink")
        return path

    @staticmethod
    def get_user_chroma_dir(
        user_id: Optional[UserId],
        *,
        base_dir_override: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Get the path to the user's ChromaDB storage directory."""
        user_dir = DatabasePaths.get_user_base_directory(user_id, base_dir_override=base_dir_override)
        chroma_dir = user_dir / DatabasePaths.CHROMA_SUBDIR
        _ensure_dir(chroma_dir, label="chroma storage")
        return chroma_dir

    @staticmethod
    def get_user_vector_store_dir(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's vector store directory."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        vector_dir = user_dir / DatabasePaths.VECTOR_STORE_SUBDIR
        _ensure_dir(vector_dir, label="vector store")
        return vector_dir

    @staticmethod
    def get_user_voices_dir(
        user_id: Optional[UserId],
        *,
        base_dir_override: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Get the path to the user's voices directory (including subdirs)."""
        user_dir = DatabasePaths.get_user_base_directory(
            user_id,
            base_dir_override=base_dir_override,
        )
        voices_dir = user_dir / DatabasePaths.VOICES_SUBDIR
        _ensure_dir(voices_dir, label="voices")
        _ensure_dir(voices_dir / "uploads", label="voice uploads")
        _ensure_dir(voices_dir / "processed", label="voice processed")
        _ensure_dir(voices_dir / "temp", label="voice temp")
        _ensure_dir(voices_dir / "metadata", label="voice metadata")
        return voices_dir

    @staticmethod
    def get_user_voice_registry_db_path(
        user_id: Optional[UserId],
        *,
        base_dir_override: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Get the path to the user's persistent voice registry database."""
        voices_dir = DatabasePaths.get_user_voices_dir(
            user_id,
            base_dir_override=base_dir_override,
        )
        return voices_dir / DatabasePaths.VOICE_REGISTRY_DB_NAME

    @staticmethod
    def get_user_chatbooks_dir(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's chatbooks directory."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        chatbooks_dir = user_dir / DatabasePaths.CHATBOOKS_SUBDIR
        _ensure_dir(chatbooks_dir, label="chatbooks")
        return chatbooks_dir

    @staticmethod
    def get_user_chatbooks_exports_dir(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's chatbooks exports directory."""
        chatbooks_dir = DatabasePaths.get_user_chatbooks_dir(user_id)
        exports_dir = chatbooks_dir / DatabasePaths.CHATBOOKS_EXPORTS_SUBDIR
        _ensure_dir(exports_dir, label="chatbooks exports")
        return exports_dir

    @staticmethod
    def get_user_chatbooks_imports_dir(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's chatbooks imports directory."""
        chatbooks_dir = DatabasePaths.get_user_chatbooks_dir(user_id)
        imports_dir = chatbooks_dir / DatabasePaths.CHATBOOKS_IMPORTS_SUBDIR
        _ensure_dir(imports_dir, label="chatbooks imports")
        return imports_dir

    @staticmethod
    def get_user_chatbooks_temp_dir(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's chatbooks temp directory."""
        chatbooks_dir = DatabasePaths.get_user_chatbooks_dir(user_id)
        temp_dir = chatbooks_dir / DatabasePaths.CHATBOOKS_TEMP_SUBDIR
        _ensure_dir(temp_dir, label="chatbooks temp")
        return temp_dir

    @staticmethod
    def get_user_reading_imports_dir(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's reading import staging directory."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        imports_dir = user_dir / DatabasePaths.READING_IMPORTS_SUBDIR
        _ensure_dir(imports_dir, label="reading imports")
        return imports_dir

    @staticmethod
    def get_user_persona_visuals_dir(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's persona visual asset directory."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        visuals_dir = user_dir / DatabasePaths.PERSONA_VISUALS_SUBDIR
        _ensure_dir(visuals_dir, label="persona visuals")
        return visuals_dir

    @staticmethod
    def get_user_visual_identities_dir(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's shared visual identity asset directory."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        visuals_dir = user_dir / DatabasePaths.VISUAL_IDENTITIES_SUBDIR
        _ensure_dir(visuals_dir, label="visual identities")
        return visuals_dir

    @staticmethod
    def get_user_rewrite_cache_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's rewrite cache file."""
        base_path = DatabasePaths.get_user_db_base_dir(allow_legacy_alias=True)
        user_dir, _ = _build_user_dir(base_path, user_id)
        cache_dir = user_dir / DatabasePaths.REWRITE_CACHE_SUBDIR
        _ensure_dir(cache_dir, label="rewrite cache")
        return cache_dir / "rewrite_cache.jsonl"

    @staticmethod
    def get_user_rag_personalization_path(user_id: Optional[UserId]) -> Path:
        """Get the path to the user's RAG personalization file."""
        user_dir = DatabasePaths.get_user_base_directory(user_id)
        return user_dir / "rag_personalization.json"

    @staticmethod
    def get_all_user_db_paths(user_id: Optional[UserId]) -> dict[str, Path]:
        """
        Get all database paths for a user.

        Returns:
            Dictionary mapping database types to their paths
        """
        return {
            "media": DatabasePaths.get_media_db_path(user_id),
            "chacha": DatabasePaths.get_chacha_db_path(user_id),
            "prompts": DatabasePaths.get_prompts_db_path(user_id),
            "audit": DatabasePaths.get_audit_db_path(user_id),
            "evaluations": DatabasePaths.get_evaluations_db_path(user_id),
            "personalization": DatabasePaths.get_personalization_db_path(user_id),
            "workflows": DatabasePaths.get_workflows_db_path(user_id),
            "workflows_scheduler": DatabasePaths.get_workflows_scheduler_db_path(user_id),
            "research_sessions": DatabasePaths.get_research_sessions_db_path(user_id),
            "kanban": DatabasePaths.get_kanban_db_path(user_id),
            "slides": DatabasePaths.get_slides_db_path(user_id),
            "explainer": DatabasePaths.get_explainer_db_path(user_id),
        }

    @staticmethod
    def validate_database_structure(user_id: Optional[UserId]) -> bool:
        """
        Validate that all required directories exist for a user.

        Args:
            user_id: The user's ID

        Returns:
            True if all directories exist or were created successfully
        """
        try:
            DatabasePaths.get_all_user_db_paths(user_id)
            logger.info(f"Database structure validated for user {user_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to validate database structure for user {user_id}: {e}")
            return False

    @staticmethod
    def get_single_user_id() -> int:
        """
        Get the user ID for single-user mode.

        Returns:
            The configured single-user ID (typically 1)
        """
        return int(settings.get("SINGLE_USER_FIXED_ID", "1"))


# Convenience functions for backward compatibility
def get_user_media_db_path(user_id: Optional[UserId]) -> str:
    """Get the media database path for a user (returns string for compatibility)."""
    return str(DatabasePaths.get_media_db_path(user_id))


def get_user_chacha_db_path(user_id: Optional[UserId]) -> str:
    """Get the ChaChaNotes database path for a user (returns string for compatibility)."""
    return str(DatabasePaths.get_chacha_db_path(user_id))


def get_user_prompts_db_path(user_id: Optional[UserId]) -> str:
    """Get the prompts database path for a user (returns string for compatibility)."""
    return str(DatabasePaths.get_prompts_db_path(user_id))


def ensure_user_database_structure(user_id: Optional[UserId]) -> bool:
    """
    Ensure all database directories exist for a user.

    Args:
        user_id: The user's ID

    Returns:
        True if successful
    """
    return DatabasePaths.validate_database_structure(user_id)
