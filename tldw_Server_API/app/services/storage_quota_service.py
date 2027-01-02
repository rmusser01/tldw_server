# storage_quota_service.py
# Description: User storage quota management service with async operations
#
# Imports
import asyncio
import contextlib
import copy
import inspect
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

#
# 3rd-party imports
from cachetools import TTLCache
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError, StorageError, UserNotFoundError
from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import (
    FILE_CATEGORY_TTS_AUDIO,
    FILE_CATEGORY_VOICE_CLONE,
    RETENTION_POLICY_PURGE_PENDING,
    SOURCE_FEATURE_VN_ASSETS,
    AuthnzGeneratedFilesRepo,
    _TransactionBoundPool,
    is_vn_item_source_ref,
)
from tldw_Server_API.app.core.AuthNZ.repos.storage_quotas_repo import (
    DEFAULT_HARD_LIMIT_PCT,
    DEFAULT_SOFT_LIMIT_PCT,
    AuthnzStorageQuotasRepo,
    evaluate_storage_allocation,
)

#
# Local imports
from tldw_Server_API.app.core.AuthNZ.settings import Settings, get_settings
from tldw_Server_API.app.core.config import usage_quotas_enabled
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_original_usage import original_usage, set_original_usage
from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
    NativeQuotaConflictError,
    NativeQuotaOwner,
    NativeQuotaReservation,
    NativeQuotaReservationStore,
)
from tldw_Server_API.app.core.Metrics import get_metrics_registry
from tldw_Server_API.app.core.Storage.file_integrity import generated_file_bytes_match
from tldw_Server_API.app.core.Usage import quota_checks, quota_resolver
from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo

STORAGE_QUOTA_KEY = "limits.storage_quota_mb"
_NATIVE_STORAGE_DIRECTORIES = {"chat_assets", DatabasePaths.SECTION_AUDIO_SUBDIR}


async def _run_blocking_with_lock(func: Callable[[], None]) -> None:
    """Drain a blocking filesystem call before cancellation releases the caller's lock."""
    running = asyncio.create_task(asyncio.to_thread(func))
    cancelled = False
    while not running.done():
        try:
            await asyncio.shield(running)
        except asyncio.CancelledError:
            cancelled = True
    await running
    if cancelled:
        raise asyncio.CancelledError


def quota_view(used_mb: float, quota_mb: Optional[int]) -> dict[str, Any]:
    """Quota-derived fields for a usage figure; a None quota means unlimited (spec 2 §5)."""
    if quota_mb is None:
        return {"quota_mb": None, "available_mb": None, "usage_percentage": None}
    return {
        "quota_mb": quota_mb,
        "available_mb": round(max(0.0, quota_mb - used_mb), 2),
        # A zero quota is fully used by definition.
        "usage_percentage": round(used_mb / quota_mb * 100, 1) if quota_mb > 0 else 100.0,
    }


async def resolved_storage_quota_mb(
    user_id: Any, *, db_pool: Optional[DatabasePool] = None,
) -> Optional[int]:
    """The user's enforced limits.storage_quota_mb (user > team > org); None is unlimited."""
    uid = quota_checks.as_quota_user_id(user_id)
    if uid is None:
        return None
    value = (
        await quota_resolver.user_quota(uid, STORAGE_QUOTA_KEY) if db_pool is None
        else await quota_resolver.user_quota(uid, STORAGE_QUOTA_KEY, db_pool=db_pool)
    )
    return None if value is None else int(value)


async def with_resolved_storage_quotas(users: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep export order and per-user quota resolution while reading the native ledger in batches."""
    ids = [uid for user in users if (uid := quota_checks.as_quota_user_id(user.get("id"))) is not None]
    usage = await (await get_storage_service()).native_usage_by_user(ids) if ids else {}
    return [await with_resolved_storage_quota(user, native_by_user=usage) for user in users]


async def with_resolved_storage_quota(
    user: dict[str, Any], *, native_by_user: dict[int, dict[str, int]] | None = None
) -> dict[str, Any]:
    """A copy of a users row whose storage_quota_mb is the enforced value, not the legacy column."""
    row = dict(user)
    row["storage_quota_mb"] = await resolved_storage_quota_mb(row.get("id"))
    uid = quota_checks.as_quota_user_id(row.get("id"))
    if uid is not None:
        if native_by_user is None:
            native = await (await get_storage_service()).native_usage(uid)
        else:
            native = native_by_user[uid]
        legacy = float(row.get("legacy_storage_used_mb", row.get("storage_used_mb", 0.0)) or 0.0)
        row["legacy_storage_used_mb"] = legacy
        row["native_storage_used_mb"] = native["bytes"] / 1048576
        row["storage_used_mb"] = legacy + row["native_storage_used_mb"]
    return row


#######################################################################################################################
#
# Storage Quota Service Class

class StorageQuotaService:
    """Service for managing user storage quotas and tracking usage"""

    def __init__(
        self,
        db_pool: Optional[DatabasePool] = None,
        settings: Optional[Settings] = None
    ):
        """Initialize storage quota service"""
        self.settings = settings or get_settings()
        self.db_pool = db_pool
        self._quota_db_pool: Optional[DatabasePool] = None

        # TTL cache for quota checks (5 minutes)
        self.quota_cache = TTLCache(maxsize=1000, ttl=300)

        # TTL cache for storage calculations (10 minutes)
        self.storage_cache = TTLCache(maxsize=1000, ttl=600)

        self._initialized = False

    async def initialize(self):
        """Initialize the storage quota service"""
        if self._initialized:
            return

        if not self.db_pool:
            self.db_pool = await get_db_pool()

        self._initialized = True
        logger.info("StorageQuotaService initialized")

    @contextlib.asynccontextmanager
    async def _accounting_transaction(self) -> AsyncIterator["StorageQuotaService"]:
        """Keep required ledger reads and generated-file counter changes on one commit."""
        if isinstance(self.db_pool, _TransactionBoundPool):
            yield self
            return
        unlinks: list[dict[str, Any]] = []
        try:
            async with self.db_pool.transaction() as conn:
                bound = copy.copy(self)
                bound.db_pool = _TransactionBoundPool(conn, postgres=self._is_postgres_backend())
                bound._quota_db_pool = bound.db_pool
                bound.quota_cache = TTLCache(maxsize=1000, ttl=300)
                bound.storage_cache = TTLCache(maxsize=1000, ttl=600)
                # Physical voice cleanup must follow the owning commit, never a rolled-back delete.
                bound._unlink_voice_clone_file = unlinks.append
                yield bound
        finally:
            self.quota_cache.clear()
            self.storage_cache.clear()
        for record in unlinks:
            self._unlink_voice_clone_file(record)

    async def register_media_original(
        self, user_id: int, media_db: Any, *, media_id: int, file_size: int, **metadata: Any,
    ) -> None:
        """Charge and publish one staged original while serializing competing owner writes."""
        if not self._initialized:
            await self.initialize()
        if isinstance(self.db_pool, _TransactionBoundPool):
            raise StorageError("Original registration requires an independent accounting transaction")
        if file_size < 0:
            raise ValueError("Negative original file size")
        async with self._accounting_transaction() as bound:
            denied = await bound._account_original(user_id, media_db, media_id, file_size)
            if denied is None:
                # Keep the file copy outside the lock. A failed registration
                # rolls back the pending charge.
                media_db.insert_media_file(
                    media_id=media_id, file_type="original", file_size=file_size,
                    replace_original=True, **metadata,
                )
        # Preserve any repair of a prior interrupted admission before refusing this one.
        if denied is not None:
            raise denied

    async def reconcile_media_originals(self, user_id: int, media_db: Any) -> None:
        """Repair an interrupted accounting commit from the owner's active MediaFiles."""
        if not self._initialized:
            await self.initialize()
        async with self._accounting_transaction() as bound:
            await bound._account_original(user_id, media_db, 0, None)

    async def _account_original(
        self, user_id: int, media_db: Any, media_id: int, file_size: int | None,
    ) -> QuotaExceededError | None:
        """Rebuild this component without replacing unrelated usage or counting old versions."""
        from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_files_repository import (
            MediaFilesRepository,
        )

        if self.db_pool is None:
            raise StorageError("Original accounting requires an initialized database pool")
        repo = await self.get_generated_files_repo()
        await repo.lock_quota_scopes(user_id=user_id, org_id=None, team_id=None)
        recorded = await original_usage(self.db_pool, user_id)
        if recorded is None:
            raise UserNotFoundError(str(user_id))
        total, charged = recorded
        active, previous = MediaFilesRepository.from_legacy_db(media_db).original_usage_bytes(user_id, media_id)
        retained = active if file_size is None else active - previous + file_size
        unrelated = max(0, total - charged)
        denied = None
        if file_size is not None:
            native = await self.native_usage(user_id)
            limit = await quota_resolver.uncached_user_quota(user_id, STORAGE_QUOTA_KEY, db_pool=self.db_pool)
            projected = (unrelated + retained + native["bytes"]) / 1048576
            if limit is not None and projected > limit:
                denied = QuotaExceededError(projected, limit)
                retained = active
        if retained != charged or total < charged:
            gateway = VersionedUserWriteGateway("postgres" if self.db_pool.pool is not None else "sqlite")
            await set_original_usage(
                self.db_pool, user_id, gateway=gateway, total_bytes=unrelated + retained, original_bytes=retained,
            )
        return denied

    async def native_usage(self, user_id: int) -> dict[str, int]:
        """Read the native ledger fresh even when legacy usage is cached."""
        if not self._initialized:
            await self.initialize()
        return await NativeQuotaReservationStore(self.db_pool).usage(user_id=user_id)

    async def native_usage_by_user(self, user_ids: list[int]) -> dict[int, dict[str, int]]:
        """Read fresh native usage for an export without populating the legacy usage cache."""
        if not self._initialized:
            await self.initialize()
        return await NativeQuotaReservationStore(self.db_pool).usage_by_user(user_ids)

    async def reserve_native_bytes(
        self, owner: NativeQuotaOwner, candidate_key: str, bytes_count: int,
    ) -> NativeQuotaReservation:
        """Reserve the original allocation under existing quota-owner locks."""
        if isinstance(self.db_pool, _TransactionBoundPool):
            raise NativeQuotaConflictError("native_quota_requires_committed_authority")
        from tldw_Server_API.app.core.Usage.quota_resolver import uncached_user_quota
        if type(bytes_count) is not int or not 0 <= bytes_count <= 2**63 - 1:
            raise ValueError('native_quota_size_required')
        NativeQuotaReservationStore.require_key(candidate_key)
        if not self._initialized:
            await self.initialize()
        async with NativeQuotaReservationStore(self.db_pool).transaction(owner) as store:
            user = await store.user(owner)
            existing = await store.resolve(owner, candidate_key)
            if existing is not None:
                if existing.size_bytes != bytes_count:
                    raise NativeQuotaConflictError('native_quota_identity_conflict')
                return existing
            if not user['is_active']:
                raise NativeQuotaConflictError('native_quota_user_unavailable')
            await store.validate_scope(owner)
            native = await store.usage(user_id=owner.user_id)
            quota = await uncached_user_quota(owner.user_id, STORAGE_QUOTA_KEY, db_pool=store.db_pool)
            projected = float(user['storage_used_mb'] or 0) + (native['bytes'] + bytes_count) / 1048576
            if quota is not None and projected > quota:
                raise QuotaExceededError(projected, quota)
            bound = copy.copy(self)
            bound.db_pool = store.db_pool
            pools = await bound.get_storage_quotas_repo()
            for scope in ({'org_id': owner.org_id}, {'team_id': owner.team_id}):
                if next(iter(scope.values())) is not None:
                    allowed, _reason = await pools.can_allocate(bytes_count, **scope)
                    if not allowed and usage_quotas_enabled():
                        status = await pools.check_quota_status(**scope)
                        raise QuotaExceededError(status['used_mb'] + bytes_count / 1048576, status['quota_mb'])
            return await store.insert(owner, candidate_key, bytes_count)

    async def resolve_native_reservation(
        self, owner: NativeQuotaOwner, candidate_key: str,
    ) -> NativeQuotaReservation | None:
        """Resolve exact original authority, including a known released outcome."""
        if isinstance(self.db_pool, _TransactionBoundPool):
            raise NativeQuotaConflictError("native_quota_requires_committed_authority")
        if not self._initialized:
            await self.initialize()
        store = NativeQuotaReservationStore(self.db_pool)
        await store.user(owner)
        return await store.resolve(owner, candidate_key)

    async def release_native_bytes(
        self, owner: NativeQuotaOwner, candidate_key: str,
    ) -> NativeQuotaReservation | None:
        """Release once only for the original descriptor after verified native removal."""
        if isinstance(self.db_pool, _TransactionBoundPool):
            raise NativeQuotaConflictError("native_quota_requires_committed_authority")
        NativeQuotaReservationStore.require_key(candidate_key)
        if not self._initialized:
            await self.initialize()
        async with NativeQuotaReservationStore(self.db_pool).transaction(owner) as store:
            await store.user(owner)
            existing = await store.resolve(owner, candidate_key)
            if existing is None:
                return None
            return await store.release(owner, candidate_key)

    async def _with_native_usage(self, user_id: int, legacy: dict[str, Any]) -> dict[str, Any]:
        """Combine cached/scanned legacy bytes with current retained reservations once."""
        native = await self.native_usage(user_id)
        user = await self._get_user_storage_info(user_id)
        if not user:
            raise UserNotFoundError(str(user_id))
        originals = int(user.get("retained_media_bytes") or 0)
        legacy_bytes = legacy["total_bytes"] + originals
        total_bytes = legacy_bytes + native["bytes"]
        total_mb = total_bytes / 1048576
        return {**legacy, 'legacy_bytes': legacy_bytes, 'legacy_mb': legacy_bytes / 1048576,
                'native_bytes': native['bytes'], 'native_mb': native['bytes'] / 1048576,
                'total_bytes': total_bytes, 'total_mb': round(total_mb, 2),
                **quota_view(total_mb, await resolved_storage_quota_mb(user_id, db_pool=self._quota_db_pool))}

    def invalidate_user_cache(self, user_id: int) -> None:
        """Invalidate in-memory quota/storage cache entries for a user."""
        self.quota_cache.pop(f"quota:{user_id}", None)
        self.storage_cache.pop(f"storage_calc:{user_id}", None)

    def _is_postgres_backend(self) -> bool:
        """
        Return True when the underlying DatabasePool is using PostgreSQL.

        Backend detection should key off DatabasePool state rather than probing
        connection method presence, which can be misleading with shimmed
        connections.
        """
        if not self.db_pool:
            return False
        if getattr(self.db_pool, "pool", None):
            return True
        backend = getattr(self.db_pool, "backend", None)
        if isinstance(backend, str):
            return backend.strip().lower() in {"postgres", "postgresql", "pg"}
        return False

    async def calculate_user_storage(
        self,
        user_id: int,
        update_database: bool = True
    ) -> dict[str, Any]:
        """
        Calculate actual storage usage for a user and optionally persist it.
        """
        if not self._initialized:
            await self.initialize()

        # Check cache first
        cache_key = f"storage_calc:{user_id}"
        if cache_key in self.storage_cache and not update_database:
            cached = self.storage_cache[cache_key]
            return await self._with_native_usage(user_id, cached)

        # Calculate storage in thread pool
        user_dir = Path(self.settings.USER_DATA_BASE_PATH) / str(user_id)
        size_bytes = await asyncio.to_thread(
            self._calculate_directory_size,
            str(user_dir),
            True,
        )

        # Also calculate ChromaDB if configured
        chroma_bytes = 0
        if self.settings.CHROMADB_BASE_PATH:
            chroma_dir = Path(self.settings.CHROMADB_BASE_PATH) / str(user_id)
            chroma_bytes = await asyncio.to_thread(
                self._calculate_directory_size,
                str(chroma_dir)
            )

        total_bytes = size_bytes + chroma_bytes
        total_mb = total_bytes / (1024 * 1024)

        # The scan excludes the retained tree. Add its authoritative component
        # in the update itself so a concurrent admission cannot be overwritten.
        if update_database:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres_backend():
                    exists_row = await conn.fetchrow("SELECT 1 FROM users WHERE id = $1", user_id)
                else:
                    exists_cur = await conn.execute("SELECT 1 FROM users WHERE id = ?", (user_id,))
                    exists_row = await exists_cur.fetchone()
                if not exists_row:
                    raise UserNotFoundError(f"User {user_id}")
                gateway = VersionedUserWriteGateway(
                    "postgres" if self._is_postgres_backend() else "sqlite"
                )
                if self._is_postgres_backend():
                    await gateway.execute_update(
                        conn,
                        user_id=user_id,
                        profile_visible_fields=("storage_used_mb",),
                        statement="UPDATE users SET storage_used_mb = $1 + COALESCE(retained_media_bytes, 0) / 1048576.0 WHERE id = $2",
                        parameters=(total_mb, user_id),
                    )
                else:
                    await gateway.execute_update(
                        conn,
                        user_id=user_id,
                        profile_visible_fields=("storage_used_mb",),
                        statement="UPDATE users SET storage_used_mb = ? + COALESCE(retained_media_bytes, 0) / 1048576.0 WHERE id = ?",
                        parameters=(total_mb, user_id),
                    )

            # Invalidate quota cache
            self.quota_cache.pop(f"quota:{user_id}", None)
            quota_mb = await resolved_storage_quota_mb(user_id)
            logger.info(
                f"Recalculated storage for user {user_id}: {total_mb:.2f}MB / "
                f"{'unlimited' if quota_mb is None else f'{quota_mb}MB'}"
            )

        result = {
            "user_id": user_id,
            "user_data_bytes": size_bytes,
            "user_data_mb": round(size_bytes / (1024 * 1024), 2),
            "chromadb_bytes": chroma_bytes,
            "chromadb_mb": round(chroma_bytes / (1024 * 1024), 2),
            "total_bytes": total_bytes,
            "total_mb": round(total_mb, 2),
            "calculated_at": datetime.utcnow().isoformat()
        }

        # Resolve native usage before caching so missing users raise without polluting storage_cache
        resolved = await self._with_native_usage(user_id, result)
        self.storage_cache[cache_key] = result
        return resolved

    async def check_quota(
        self,
        user_id: int,
        new_bytes: int,
        raise_on_exceed: bool = False
    ) -> tuple[bool, dict[str, Any]]:
        """
        Check if user has quota for new content

        Args:
            user_id: User's database ID
            new_bytes: Size of new content in bytes
            raise_on_exceed: Raise exception if quota exceeded

        Returns:
            Tuple of (has_quota, quota_info)

        Raises:
            QuotaExceededError: If quota exceeded and raise_on_exceed is True
        """
        if not self._initialized:
            await self.initialize()

        # Other processes can replace retained files during the cache lifetime.
        user_info = await self._get_user_storage_info(user_id)
        if not user_info:
            raise UserNotFoundError(f"User {user_id}")
        current_mb = float(user_info["storage_used_mb"])
        self.quota_cache[f"quota:{user_id}"] = current_mb
        legacy_mb = current_mb
        native_mb = (await self.native_usage(user_id))['bytes'] / 1048576
        current_mb += native_mb
        quota_mb = await resolved_storage_quota_mb(user_id, db_pool=self._quota_db_pool)

        # Emit gauges for current values
        try:
            reg = get_metrics_registry()
            reg.set_gauge("user_storage_used_mb", float(current_mb), labels={"user_id": str(user_id)})
            if quota_mb is not None:
                reg.set_gauge("user_storage_quota_mb", float(quota_mb), labels={"user_id": str(user_id)})
        except Exception as e:
            logger.debug(f"storage_quota: failed to record gauges for user {user_id}: {e}")
            try:
                get_metrics_registry().increment(
                    "app_warning_events_total",
                    labels={"component": "storage_quota", "event": "metrics_record_failed"},
                )
            except Exception:
                logger.debug("metrics increment failed for storage_quota metrics_record_failed")

        # Calculate new usage
        new_mb = new_bytes / (1024 * 1024)
        projected_mb = current_mb + new_mb
        # The resolver already returns None when usage quotas are off (spec 2).
        has_quota = quota_mb is None or projected_mb <= quota_mb

        quota_info = {
            "user_id": user_id,
            "current_usage_mb": round(current_mb, 2),
            "legacy_usage_mb": legacy_mb,
            "native_usage_mb": native_mb,
            "new_size_mb": round(new_mb, 2),
            "projected_usage_mb": round(projected_mb, 2),
            "has_quota": has_quota,
            **quota_view(current_mb, quota_mb),
        }

        if not has_quota and raise_on_exceed:
            raise QuotaExceededError(projected_mb, quota_mb)

        return has_quota, quota_info

    async def update_usage(
        self,
        user_id: int,
        bytes_delta: int,
        operation: str = "add"
    ) -> dict[str, Any]:
        """
        Update storage usage for a user

        Args:
            user_id: User's database ID
            bytes_delta: Bytes to add or remove
            operation: 'add' or 'remove'

        Returns:
            Updated storage information
        """
        if not self._initialized:
            await self.initialize()

        mb_delta = bytes_delta / (1024 * 1024)
        if operation == "remove":
            mb_delta = -mb_delta

        try:
            # A required ledger read must fail before a legacy counter can commit.
            native_usage = (await self.native_usage(user_id))['bytes'] / 1048576
            async with self.db_pool.transaction() as conn:
                gateway = VersionedUserWriteGateway(
                    "postgres" if self._is_postgres_backend() else "sqlite"
                )
                if self._is_postgres_backend():
                    await gateway.execute_update(
                        conn,
                        user_id=user_id,
                        profile_visible_fields=("storage_used_mb",),
                        statement=
                        """
                        UPDATE users
                        SET storage_used_mb = GREATEST(0.0, COALESCE(retained_media_bytes, 0) / 1048576.0, COALESCE(storage_used_mb, 0) + $1)
                        WHERE id = $2
                        """,
                        parameters=(mb_delta, user_id),
                    )
                    result = await conn.fetchrow(
                        "SELECT storage_used_mb FROM users WHERE id = $1",
                        user_id,
                    )
                    if not result:
                        raise UserNotFoundError(f"User {user_id}")
                    new_usage = float(result['storage_used_mb'])

                else:
                    await gateway.execute_update(
                        conn,
                        user_id=user_id,
                        profile_visible_fields=("storage_used_mb",),
                        statement=
                        """
                        UPDATE users
                        SET storage_used_mb = MAX(0.0, COALESCE(retained_media_bytes, 0) / 1048576.0, COALESCE(storage_used_mb, 0) + ?)
                        WHERE id = ?
                        """,
                        parameters=(mb_delta, user_id),
                    )

                    cursor = await conn.execute(
                        "SELECT storage_used_mb FROM users WHERE id = ?",
                        (user_id,)
                    )
                    result = await cursor.fetchone()

                    if not result:
                        raise UserNotFoundError(f"User {user_id}")

                    new_usage = float(result[0])

            # Normal writes resolve after commit; a VN view reads on its owning
            # connection while the outer accounting transaction is still open.
            quota = await resolved_storage_quota_mb(user_id, db_pool=self._quota_db_pool)

            # Invalidate cache
            cache_key = f"quota:{user_id}"
            self.quota_cache.pop(cache_key, None)

            legacy_usage = new_usage
            new_usage += native_usage
            # Check if over quota
            if quota is not None and new_usage > quota:
                logger.warning(
                    f"User {user_id} exceeded quota: {new_usage:.2f}MB / {quota}MB"
                )

            # Log significant changes
            if abs(mb_delta) > 10:  # Log changes over 10MB
                logger.info(
                    f"Updated storage for user {user_id}: "
                    f"{operation} {abs(mb_delta):.2f}MB "
                    f"(new total: {new_usage:.2f}MB / "
                    f"{'unlimited' if quota is None else f'{quota}MB'})"
                )

            # Update gauges
            try:
                reg = get_metrics_registry()
                reg.set_gauge("user_storage_used_mb", float(new_usage), labels={"user_id": str(user_id)})
                if quota is not None:
                    reg.set_gauge("user_storage_quota_mb", float(quota), labels={"user_id": str(user_id)})
            except Exception as e:
                logger.debug(f"storage_quota: failed to record updated gauges for user {user_id}: {e}")
                try:
                    get_metrics_registry().increment(
                        "app_warning_events_total",
                        labels={"component": "storage_quota", "event": "metrics_record_failed"},
                    )
                except Exception:
                    logger.debug("metrics increment failed for storage_quota metrics_record_failed")

            view = quota_view(new_usage, quota)
            return {
                "user_id": user_id,
                "storage_used_mb": round(new_usage, 2),
                "legacy_storage_used_mb": legacy_usage,
                "native_storage_used_mb": native_usage,
                "storage_quota_mb": quota,
                "available_mb": view["available_mb"],
                "usage_percentage": view["usage_percentage"],
            }

        except Exception as e:
            logger.error(f"Failed to update storage usage: {e}")
            raise StorageError(f"Failed to update storage usage: {e}") from e


    # ---- Filesystem and reporting helpers ----
    def _calculate_directory_size(self, path: str, exclude_native: bool = False) -> int:
        """Calculate directory size (runs in thread pool)."""
        total = 0
        path_obj = Path(path).expanduser().resolve()
        if not path_obj.exists():
            return 0
        from tldw_Server_API.app.core.Storage import media_storage_root

        managed = media_storage_root() / path_obj.name / "media"
        try:
            for entry in path_obj.rglob('*'):
                if entry.parent.parent == managed and entry.name.startswith("original"):
                    continue
                if exclude_native and entry.relative_to(path_obj).parts[0] in _NATIVE_STORAGE_DIRECTORIES:
                    continue
                if entry.is_file():
                    try:
                        total += entry.stat().st_size
                    except (OSError, PermissionError):
                        continue
        except (OSError, PermissionError) as e:
            logger.error(f"Error calculating size for {path}: {e}")
        return total

    async def user_quota_status(self, user_id: int) -> dict[str, Any]:
        """The user's quota as a QuotaStatus-shaped dict; has_quota means "a quota is set" (read-only)."""
        if not self._initialized:
            await self.initialize()
        user_info = await self._get_user_storage_info(user_id)
        if not user_info:
            raise UserNotFoundError(f"User {user_id}")
        legacy_used = float(user_info["storage_used_mb"])
        native_used = (await self.native_usage(user_id))['bytes'] / 1048576
        used = legacy_used + native_used
        quota = await resolved_storage_quota_mb(user_id)
        view = quota_view(used, quota)
        return {
            "quota_mb": quota,
            "used_mb": round(used, 2),
            "legacy_used_mb": legacy_used,
            "native_used_mb": native_used,
            "remaining_mb": view["available_mb"],
            "usage_pct": view["usage_percentage"] if view["usage_percentage"] is not None else 0.0,
            "has_quota": quota is not None,
            "at_soft_limit": view["usage_percentage"] is not None
            and view["usage_percentage"] >= DEFAULT_SOFT_LIMIT_PCT,
            "at_hard_limit": view["usage_percentage"] is not None
            and view["usage_percentage"] >= DEFAULT_HARD_LIMIT_PCT,
        }

    async def get_storage_breakdown(self, user_id: int) -> dict[str, Any]:
        """Get detailed storage breakdown by file type for a user."""
        if not self._initialized:
            await self.initialize()
        user_dir = Path(self.settings.USER_DATA_BASE_PATH) / str(user_id)
        breakdown = await asyncio.to_thread(
            self._calculate_storage_breakdown,
            str(user_dir)
        )
        user_info = await self._get_user_storage_info(user_id)
        if not user_info:
            raise UserNotFoundError(f"User {user_id}")
        native = await self.native_usage(user_id)
        breakdown['native'] = {**native, 'mb': native['bytes'] / 1048576}
        breakdown.update({
            "user_id": user_id,
            "quota_mb": await resolved_storage_quota_mb(user_id),
            "current_usage_mb": float(user_info['storage_used_mb']) + native['bytes'] / 1048576,
            "legacy_usage_mb": float(user_info['storage_used_mb']),
            "native_usage_mb": native['bytes'] / 1048576
        })
        return breakdown

    def _calculate_storage_breakdown(self, path: str) -> dict[str, Any]:
        """Calculate storage breakdown by top-level category under the user dir."""
        breakdown = {
            "media": {"count": 0, "bytes": 0},
            "notes": {"count": 0, "bytes": 0},
            "embeddings": {"count": 0, "bytes": 0},
            "exports": {"count": 0, "bytes": 0},
            "temp": {"count": 0, "bytes": 0},
            "other": {"count": 0, "bytes": 0}
        }
        path_obj = Path(path)
        if not path_obj.exists():
            return breakdown
        try:
            for entry in path_obj.rglob('*'):
                if entry.relative_to(path_obj).parts[0] in _NATIVE_STORAGE_DIRECTORIES:
                    continue
                if entry.is_file():
                    try:
                        size = entry.stat().st_size
                        relative_path = entry.relative_to(path_obj)
                        parts = relative_path.parts
                        category = parts[0] if parts and parts[0] in breakdown else "other"
                        breakdown[category]["count"] += 1
                        breakdown[category]["bytes"] += size
                    except (OSError, PermissionError):
                        continue
        except (OSError, PermissionError) as e:
            logger.error(f"Error calculating breakdown for {path}: {e}")
        for category in breakdown:
            breakdown[category]["mb"] = round(breakdown[category]["bytes"] / (1024 * 1024), 2)
        return breakdown

    async def set_user_quota(
        self, user_id: int, quota_mb: Optional[int], *, updated_by: Optional[int] = None
    ) -> dict[str, Any]:
        """Set (or, with None, remove) the user's own limits.storage_quota_mb override (spec 2 §5)."""
        if not self._initialized:
            await self.initialize()
        if quota_mb is not None and int(quota_mb) < 0:
            raise ValueError("quota_mb must be >= 0, or None to remove the user's value")
        user_info = await self._get_user_storage_info(user_id)
        if not user_info:
            raise UserNotFoundError(f"User {user_id}")
        repo = UserProfileOverridesRepo(self.db_pool)
        try:
            await repo.ensure_tables()
            if quota_mb is None:
                async with self.db_pool.transaction() as conn:
                    gateway = VersionedUserWriteGateway(
                        "postgres" if self._is_postgres_backend() else "sqlite"
                    )
                    floor = await gateway.capture_floor(conn, user_id=int(user_id))
                    await repo.delete_override(user_id=int(user_id), key=STORAGE_QUOTA_KEY, db_conn=conn)
                    await gateway.final_touch(conn, user_id=int(user_id), version_floor=floor)
            else:
                await repo.upsert_override(
                    user_id=int(user_id), key=STORAGE_QUOTA_KEY, value=int(quota_mb), updated_by=updated_by
                )
        except Exception as e:
            logger.error(f"Failed to set user quota: {e}")
            raise StorageError(f"Failed to set quota: {e}") from e
        quota_resolver.invalidate_user(int(user_id))
        effective = await resolved_storage_quota_mb(user_id)
        legacy = float(user_info['storage_used_mb'])
        native = (await self.native_usage(user_id))['bytes'] / 1048576
        used = legacy + native
        logger.info(f"Set storage quota for user {user_id}: {quota_mb}MB (effective {effective})")
        view = quota_view(used, effective)
        return {
            "user_id": user_id,
            "storage_quota_mb": effective,
            "storage_used_mb": round(used, 2),
            "legacy_storage_used_mb": legacy,
            "native_storage_used_mb": native,
            "available_mb": view["available_mb"],
            "usage_percentage": view["usage_percentage"],
        }

    async def get_all_users_storage(self) -> list[dict[str, Any]]:
        """List storage usage for all active users, sorted by usage desc."""
        if not self._initialized:
            await self.initialize()

        async with self.db_pool.acquire() as conn:
            if self._is_postgres_backend():
                # PostgreSQL
                users = await conn.fetch(
                    """
                    SELECT id, username, storage_used_mb
                    FROM users
                    WHERE is_active = TRUE
                    ORDER BY storage_used_mb DESC
                    """
                )
            else:
                # SQLite
                cursor = await conn.execute(
                    """
                    SELECT id, username, storage_used_mb
                    FROM users
                    WHERE is_active = 1
                    ORDER BY storage_used_mb DESC
                    """
                )
                rows = await cursor.fetchall()
                cols = [desc[0] for desc in cursor.description] if cursor.description else []
                users = [dict(zip(cols, row)) for row in rows]

        result = []
        for user in users:
            legacy_used = float(user.get('storage_used_mb', 0) or 0)
            native_used = (await self.native_usage(user['id']))['bytes'] / 1048576
            used = legacy_used + native_used
            quota = await resolved_storage_quota_mb(user.get('id'))
            result.append({
                "user_id": user.get('id'),
                "username": user.get('username'),
                "storage_used_mb": round(used, 2),
                "legacy_storage_used_mb": legacy_used,
                "native_storage_used_mb": native_used,
                "storage_quota_mb": quota,
                **{k: v for k, v in quota_view(used, quota).items() if k != "quota_mb"},
            })
        return sorted(result, key=lambda user: user['storage_used_mb'], reverse=True)

    async def cleanup_temp_files(self, user_id: Optional[int] = None, older_than_hours: int = 24) -> dict[str, Any]:
        """Delete temp files older than the threshold for one or all users."""
        if not self._initialized:
            await self.initialize()
        cutoff_time = datetime.now() - timedelta(hours=older_than_hours)
        if user_id:
            temp_dirs = [Path(self.settings.USER_DATA_BASE_PATH) / str(user_id) / "temp"]
        else:
            base_path = Path(self.settings.USER_DATA_BASE_PATH)
            temp_dirs = list(base_path.glob("*/temp"))
        loop = asyncio.get_event_loop()
        stats = await loop.run_in_executor(
            None,  # Use default executor (self.executor was undefined)
            self._cleanup_temp_directories,
            temp_dirs,
            cutoff_time
        )
        if stats['files_deleted'] > 0:
            logger.info(
                f"Cleaned up {stats['files_deleted']} temp files ({stats['bytes_freed'] / (1024*1024):.2f}MB)"
            )
        return stats

    def _cleanup_temp_directories(self, temp_dirs: list[Path], cutoff_time: datetime) -> dict[str, Any]:
        """Filesystem worker to cleanup temp directories."""
        stats = {"files_deleted": 0, "bytes_freed": 0, "errors": 0}
        for temp_dir in temp_dirs:
            if not temp_dir.exists():
                continue
            try:
                for file_path in temp_dir.rglob('*'):
                    if file_path.is_file():
                        try:
                            mtime = datetime.fromtimestamp(file_path.stat().st_mtime)
                            if mtime < cutoff_time:
                                size = file_path.stat().st_size
                                file_path.unlink()
                                stats['files_deleted'] += 1
                                stats['bytes_freed'] += size
                        except (OSError, PermissionError):
                            stats['errors'] += 1
                            continue
            except (OSError, PermissionError):
                stats['errors'] += 1
                continue
        return stats

    async def _get_user_storage_info(self, user_id: int) -> Optional[dict[str, Any]]:
        """Get user storage info from the database."""
        return await self.db_pool.fetchone(
            "SELECT storage_used_mb, retained_media_bytes FROM users WHERE id = ?",
            user_id
        )

    async def shutdown(self):
        """Shutdown hook retained for compatibility."""
        self._initialized = False
        self.quota_cache.clear()
        self.storage_cache.clear()
        logger.info("StorageQuotaService shutdown complete (no dedicated executor)")

    # =========================================================================
    # Team/Org Quota Management (using storage_quotas table)
    # =========================================================================

    async def get_storage_quotas_repo(self) -> AuthnzStorageQuotasRepo:
        """Get the storage quotas repository."""
        if not self._initialized:
            await self.initialize()
        return AuthnzStorageQuotasRepo(db_pool=self.db_pool)

    async def get_generated_files_repo(self) -> AuthnzGeneratedFilesRepo:
        """Get the generated files repository."""
        if not self._initialized:
            await self.initialize()
        return AuthnzGeneratedFilesRepo(db_pool=self.db_pool)

    async def get_org_quota(self, org_id: int) -> dict[str, Any]:
        """Get storage quota status for an organization."""
        repo = await self.get_storage_quotas_repo()
        status = await repo.check_quota_status(org_id=org_id)
        status["org_id"] = org_id
        return status

    async def get_team_quota(self, team_id: int) -> dict[str, Any]:
        """Get storage quota status for a team."""
        repo = await self.get_storage_quotas_repo()
        status = await repo.check_quota_status(team_id=team_id)
        status["team_id"] = team_id
        return status

    async def set_org_quota(
        self,
        org_id: int,
        quota_mb: int,
        soft_limit_pct: int = 80,
        hard_limit_pct: int = 100,
    ) -> dict[str, Any]:
        """Set storage quota for an organization."""
        if not self._initialized:
            await self.initialize()

        if quota_mb < 100:
            quota_mb = 100

        repo = await self.get_storage_quotas_repo()
        result = await repo.upsert_org_quota(
            org_id,
            quota_mb=quota_mb,
            soft_limit_pct=soft_limit_pct,
            hard_limit_pct=hard_limit_pct,
        )
        logger.info(f"Set org {org_id} quota: {quota_mb}MB")
        return result

    async def set_team_quota(
        self,
        team_id: int,
        quota_mb: int,
        soft_limit_pct: int = 80,
        hard_limit_pct: int = 100,
    ) -> dict[str, Any]:
        """Set storage quota for a team."""
        if not self._initialized:
            await self.initialize()

        if quota_mb < 100:
            quota_mb = 100

        repo = await self.get_storage_quotas_repo()
        result = await repo.upsert_team_quota(
            team_id,
            quota_mb=quota_mb,
            soft_limit_pct=soft_limit_pct,
            hard_limit_pct=hard_limit_pct,
        )
        logger.info(f"Set team {team_id} quota: {quota_mb}MB")
        return result

    async def check_combined_quota(
        self,
        user_id: int,
        new_bytes: int,
        org_id: Optional[int] = None,
        team_id: Optional[int] = None,
        raise_on_exceed: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        """
        Check combined quota across user, team, and org levels.

        The quota model is a shared pool:
        - User has their own quota (from users table)
        - Team/org has a shared pool quota (from storage_quotas table)
        - All levels must have sufficient space

        Returns:
            Tuple of (has_quota, quota_info)
        """
        if not self._initialized:
            await self.initialize()

        # Check user quota
        has_user_quota, user_info = await self.check_quota(
            user_id, new_bytes, raise_on_exceed=False
        )

        # Check team quota if applicable
        team_info = None
        has_team_quota = True
        if team_id:
            repo = await self.get_storage_quotas_repo()
            team_info = await repo.check_quota_status(team_id=team_id)
            has_team_quota, reason = evaluate_storage_allocation(team_info, new_bytes)
            team_info["reason"] = reason

        # Check org quota if applicable
        org_info = None
        has_org_quota = True
        if org_id:
            repo = await self.get_storage_quotas_repo()
            org_info = await repo.check_quota_status(org_id=org_id)
            has_org_quota, reason = evaluate_storage_allocation(org_info, new_bytes)
            org_info["reason"] = reason

        # Combined check
        has_quota = (has_user_quota and has_team_quota and has_org_quota) or not usage_quotas_enabled()

        combined_info = {
            "user_id": user_id,
            "has_quota": has_quota,
            "new_size_bytes": new_bytes,
            "new_size_mb": round(new_bytes / (1024 * 1024), 2),
            "user": user_info,
            "team": team_info,
            "org": org_info,
            "blocking_level": None,
        }

        if not has_quota:
            if not has_user_quota:
                combined_info["blocking_level"] = "user"
            elif not has_team_quota:
                combined_info["blocking_level"] = "team"
            elif not has_org_quota:
                combined_info["blocking_level"] = "org"

            if raise_on_exceed:
                level = combined_info["blocking_level"]
                if level == "user":
                    # Summary values are rounded for display; the exception carries actual usage.
                    used_mb = user_info["legacy_usage_mb"] + user_info["native_usage_mb"]
                    quota_mb = user_info["quota_mb"]
                else:
                    pool = team_info if level == "team" else org_info
                    used_mb = pool.get("used_mb") or 0
                    quota_mb = pool.get("quota_mb") or 0
                raise QuotaExceededError(used_mb + new_bytes / (1024 * 1024), quota_mb)

        return has_quota, combined_info

    async def update_org_usage(self, org_id: int, bytes_delta: int) -> dict[str, Any]:
        """Update storage usage for an organization."""
        if not self._initialized:
            await self.initialize()

        if not isinstance(self.db_pool, _TransactionBoundPool):
            async with self._accounting_transaction() as bound:
                return await bound.update_org_usage(org_id, bytes_delta)

        mb_delta = bytes_delta / (1024 * 1024)
        repo = await self.get_storage_quotas_repo()
        new_used = await repo.increment_org_used_mb(org_id, mb_delta)
        status = await repo.check_quota_status(org_id=org_id)

        logger.debug(f"Updated org {org_id} usage: +{mb_delta:.2f}MB (total: {new_used:.2f}MB)")
        return status

    async def update_team_usage(self, team_id: int, bytes_delta: int) -> dict[str, Any]:
        """Update storage usage for a team."""
        if not self._initialized:
            await self.initialize()

        if not isinstance(self.db_pool, _TransactionBoundPool):
            async with self._accounting_transaction() as bound:
                return await bound.update_team_usage(team_id, bytes_delta)

        mb_delta = bytes_delta / (1024 * 1024)
        repo = await self.get_storage_quotas_repo()
        new_used = await repo.increment_team_used_mb(team_id, mb_delta)
        status = await repo.check_quota_status(team_id=team_id)

        logger.debug(f"Updated team {team_id} usage: +{mb_delta:.2f}MB (total: {new_used:.2f}MB)")
        return status

    # =========================================================================
    # Generated Files Integration
    # =========================================================================

    @contextlib.asynccontextmanager
    async def file_export_transaction(self, user_id: int):
        """Serialize a Files registration and its quota charge under the existing owner lock."""
        if not self._initialized:
            await self.initialize()
        async with self._accounting_transaction() as bound:
            repo = await bound.get_generated_files_repo()
            await repo.lock_quota_scopes(user_id=user_id, org_id=None, team_id=None)
            yield bound, repo

    async def get_vn_generated_file(
        self, *, user_id: int, source_ref: str,
    ) -> dict[str, Any] | None:
        """Resolve an owned VN replay, refusing live rows with missing image bytes."""
        if not is_vn_item_source_ref(SOURCE_FEATURE_VN_ASSETS, source_ref):
            return None
        repo = await self.get_generated_files_repo()
        record = await repo.get_file_by_source_ref(
            user_id=user_id, source_feature=SOURCE_FEATURE_VN_ASSETS, source_ref=source_ref,
        )
        if record is None:
            return None

        def bytes_present() -> bool:
            """Validate the contained registration bytes on the filesystem thread."""
            root = DatabasePaths.get_user_outputs_dir(user_id).resolve()
            path = (root / str(record.get("storage_path") or "")).resolve()
            return (
                path.is_relative_to(root) and generated_file_bytes_match(
                    path, expected_size=int(record["file_size_bytes"]), checksum=record.get("checksum"),
                )
            )

        try:
            valid = await asyncio.to_thread(bytes_present)
        except OSError:
            valid = False
        if not valid:
            raise StorageError(f"Registered VN file {record['id']} has missing or invalid bytes")
        return record

    @contextlib.asynccontextmanager
    async def _vn_item_storage_transaction(
        self, *, user_id: int, source_ref: str,
    ) -> AsyncIterator[tuple["StorageQuotaService", AuthnzGeneratedFilesRepo]]:
        """Serialize publication and cleanup of one owner's VN item files."""
        repo = await self.get_generated_files_repo()
        try:
            async with repo.vn_item_transaction(user_id=user_id, source_ref=source_ref) as bound_repo:
                # Keep this transaction's quota and connection state isolated.
                bound_service = copy.copy(self)
                bound_service.db_pool = bound_repo.db_pool
                bound_service._quota_db_pool = bound_repo.db_pool
                bound_service.quota_cache = TTLCache(maxsize=1000, ttl=300)
                bound_service.storage_cache = TTLCache(maxsize=1000, ttl=600)
                yield bound_service, bound_repo
        finally:
            self.invalidate_user_cache(user_id)

    async def _register_vn_generated_file(
        self, file_values: dict[str, Any], *, check_quota: bool,
        publication_guard: Callable[[], object] | None = None,
        prepare_vn_import_bytes: Callable[[], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Commit a VN file and all applicable usage deltas together."""
        user_id, source_ref = file_values["user_id"], file_values["source_ref"]
        async with self._vn_item_storage_transaction(user_id=user_id, source_ref=source_ref) as (bound, repo):
            existing = await bound.get_vn_generated_file(user_id=user_id, source_ref=source_ref)
            if existing is not None:
                return existing
            await repo.lock_quota_scopes(user_id=user_id, org_id=file_values["org_id"], team_id=file_values["team_id"])
            if check_quota:
                await bound.check_combined_quota(
                    user_id,
                    file_values["file_size_bytes"],
                    org_id=file_values["org_id"],
                    team_id=file_values["team_id"],
                    raise_on_exceed=True,
                )
            if publication_guard is not None:
                publication_guard()
            if prepare_vn_import_bytes is not None:
                await prepare_vn_import_bytes()
                if publication_guard is not None:
                    publication_guard()
            return await bound._register_and_account_generated_file(file_values, check_quota=False)

    async def discard_vn_import_file(
        self, *, user_id: int, source_ref: str, storage_path: str,
        require_owned_file: Callable[[dict[str, Any]], Awaitable[None] | None],
        remove_bytes: Callable[[], None],
        require_delivery: Callable[[], None] | None = None,
    ) -> int | None:
        """Resolve and remove an interrupted registration under its publication lock."""
        if not is_vn_item_source_ref(SOURCE_FEATURE_VN_ASSETS, source_ref):
            raise StorageError("Invalid VN import file source")
        async with self._vn_item_storage_transaction(user_id=user_id, source_ref=source_ref) as (bound, repo):
            record = await repo.get_file_by_source_ref(
                user_id=user_id, source_feature=SOURCE_FEATURE_VN_ASSETS, source_ref=source_ref,
            )
            if require_delivery is not None:
                require_delivery()
            if record is not None:
                if record["storage_path"] != storage_path:
                    raise StorageError("VN import file registration changed")
                locked = await bound._locked_generated_file_records(repo, [record])
                if locked:
                    record = locked[0]
                    if record["storage_path"] != storage_path:
                        raise StorageError("VN import file registration changed")
                    verified = require_owned_file(record)
                    if inspect.isawaitable(verified):
                        await verified
                    if not await bound._unregister_generated_file_record(repo, record, hard_delete=True):
                        raise StorageError("VN import file registration could not be removed")
                else:
                    record = None
            if await repo.get_live_file_by_storage_path(user_id=user_id, storage_path=storage_path) is not None:
                raise StorageError("VN import file storage is still referenced")
            if require_delivery is not None:
                require_delivery()
            await _run_blocking_with_lock(remove_bytes)
            return int(record["id"]) if record else None

    async def register_generated_file(
        self,
        *,
        user_id: int,
        filename: str,
        storage_path: str,
        file_category: str,
        source_feature: str,
        file_size_bytes: int,
        org_id: Optional[int] = None,
        team_id: Optional[int] = None,
        original_filename: Optional[str] = None,
        mime_type: Optional[str] = None,
        checksum: Optional[str] = None,
        source_ref: Optional[str] = None,
        folder_tag: Optional[str] = None,
        tags: Optional[list[str]] = None,
        is_transient: bool = False,
        expires_at: Optional[datetime] = None,
        retention_policy: str = "user_default",
        check_quota: bool = True,
        file_uuid: str | None = None,
        publication_guard: Callable[[], object] | None = None,
        prepare_vn_import_bytes: Callable[[], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """
        Register a generated file and update storage usage.

        This is the main entry point for tracking generated files.
        It checks quota, creates the file record, and updates usage counters.

        Args:
            user_id: Owner user ID
            filename: Stored filename
            storage_path: Relative path to file
            file_category: Category (tts_audio, image, voice_clone, etc.)
            source_feature: Feature that generated the file
            file_size_bytes: Size in bytes
            org_id: Optional organization ID
            team_id: Optional team ID
            original_filename: Original filename
            mime_type: MIME type
            checksum: SHA-256 checksum
            source_ref: Reference to source entity
            folder_tag: Virtual folder tag
            tags: Additional tags
            is_transient: Whether file is temporary
            expires_at: Expiration timestamp
            retention_policy: Retention policy
            check_quota: Whether to check quota before registering

        Returns:
            Created file record with quota info
        """
        if not self._initialized:
            await self.initialize()

        # Validate file size upper limit (10 GB max per file)
        MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024 * 1024  # 10 GB
        if file_size_bytes > MAX_FILE_SIZE_BYTES:
            raise StorageError(
                f"File size {file_size_bytes / (1024*1024*1024):.2f} GB exceeds "
                f"maximum allowed size of {MAX_FILE_SIZE_BYTES / (1024*1024*1024):.0f} GB"
            )

        file_values = {
            "user_id": user_id,
            "filename": filename,
            "storage_path": storage_path,
            "file_category": file_category,
            "source_feature": source_feature,
            "file_size_bytes": file_size_bytes,
            "org_id": org_id,
            "team_id": team_id,
            "original_filename": original_filename,
            "mime_type": mime_type,
            "checksum": checksum,
            "source_ref": source_ref,
            "folder_tag": folder_tag,
            "tags": tags,
            "is_transient": is_transient,
            "expires_at": expires_at,
            "retention_policy": retention_policy,
        }

        if file_uuid is not None:
            file_values["file_uuid"] = file_uuid
        if is_vn_item_source_ref(source_feature, source_ref):
            return await self._register_vn_generated_file(
                file_values, check_quota=check_quota, publication_guard=publication_guard,
                prepare_vn_import_bytes=prepare_vn_import_bytes,
            )
        async with self._accounting_transaction() as bound:
            repo = await bound.get_generated_files_repo()
            await repo.lock_quota_scopes(user_id=user_id, org_id=org_id, team_id=team_id)
            return await bound._register_and_account_generated_file(file_values, check_quota=check_quota)

    async def _register_and_account_generated_file(
        self, file_values: dict[str, Any], *, check_quota: bool,
    ) -> dict[str, Any]:
        """Apply the existing registration flow using this service's pool."""
        user_id = file_values["user_id"]
        file_size_bytes = file_values["file_size_bytes"]
        org_id = file_values["org_id"]
        team_id = file_values["team_id"]
        if check_quota:
            await self.check_combined_quota(
                user_id, file_size_bytes,
                org_id=org_id, team_id=team_id,
                raise_on_exceed=True,
            )
        files_repo = await self.get_generated_files_repo()
        file_record = await files_repo.create_file(**file_values)

        if is_vn_item_source_ref(file_values["source_feature"], file_values["source_ref"]) and (
            not file_record.get("id") or file_record.get("user_id") != user_id
            or not file_record.get("storage_path")
        ):
            raise StorageError("VN registration did not return a complete file record")
        if file_record.pop("_idempotent_replay", False):
            return file_record

        # Update usage counters
        await self.update_usage(user_id, file_size_bytes, operation="add")

        if org_id:
            await self.update_org_usage(org_id, file_size_bytes)

        if team_id:
            await self.update_team_usage(team_id, file_size_bytes)

        logger.info(
            f"Registered generated file: {file_values['file_category']}/{file_values['filename']} "
            f"({file_size_bytes} bytes) for user {user_id}"
        )

        return file_record

    def _unlink_voice_clone_file(self, file_record: dict[str, Any]) -> None:
        """Best-effort cleanup for generated voice clone files removed from the DB."""
        user_id = file_record.get("user_id")
        file_category = file_record.get("file_category")
        storage_path = str(file_record.get("storage_path") or "")
        if file_category != FILE_CATEGORY_VOICE_CLONE or not user_id or not storage_path:
            return

        try:
            base_dir = DatabasePaths.get_user_voices_dir(user_id)
            resolved_path = (base_dir / storage_path).resolve()
            if resolved_path.is_relative_to(base_dir.resolve()) and resolved_path.exists():
                resolved_path.unlink()
        except Exception as exc:
            logger.debug(f"Failed to remove voice clone file {file_record.get('id')} from disk: {exc}")

    async def _apply_generated_file_usage_delta(
        self,
        file_records: list[dict[str, Any]],
        *,
        operation: str,
    ) -> None:
        """Apply aggregated user/org/team usage changes for generated files."""
        if not file_records:
            return

        user_deltas: dict[int, int] = {}
        org_deltas: dict[int, int] = {}
        team_deltas: dict[int, int] = {}
        for file_record in file_records:
            size = int(file_record.get("file_size_bytes", 0) or 0)
            if size <= 0:
                continue
            user_id = file_record.get("user_id")
            org_id = file_record.get("org_id")
            team_id = file_record.get("team_id")
            if user_id:
                user_deltas[int(user_id)] = user_deltas.get(int(user_id), 0) + size
            if org_id:
                org_deltas[int(org_id)] = org_deltas.get(int(org_id), 0) + size
            if team_id:
                team_deltas[int(team_id)] = team_deltas.get(int(team_id), 0) + size

        org_multiplier = -1 if operation == "remove" else 1
        for user_id, bytes_delta in sorted(user_deltas.items()):
            await self.update_usage(user_id, bytes_delta, operation=operation)
        for org_id, bytes_delta in sorted(org_deltas.items()):
            await self.update_org_usage(org_id, org_multiplier * bytes_delta)
        for team_id, bytes_delta in sorted(team_deltas.items()):
            await self.update_team_usage(team_id, org_multiplier * bytes_delta)

    async def _locked_generated_file_records(
        self, files_repo: AuthnzGeneratedFilesRepo, file_records: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Reread the same authorized IDs after locking all quota owners in stable order."""
        selected = {int(record["id"]): record for record in file_records if record.get("id")}

        async def read_records(ids: list[int]) -> dict[int, dict[str, Any]]:
            """Fetch each snapshot in one query, including the single-record paths."""
            if len(ids) == 1:
                record = await files_repo.get_file_by_id(ids[0])
                return {ids[0]: record} if record is not None else {}
            return {row["id"]: row for row in await files_repo.get_files_by_ids(ids)}

        current = await read_records(sorted(selected))
        for file_id, record in current.items():
            if record["user_id"] != selected[file_id]["user_id"]:
                raise StorageError("generated_file_owner_changed")
        if not current:
            return []
        users = sorted({int(record["user_id"]) for record in current.values()})
        orgs = sorted({int(record["org_id"]) for record in current.values() if record.get("org_id")})
        teams = sorted({int(record["team_id"]) for record in current.values() if record.get("team_id")})
        for user_id in users:
            await files_repo.lock_quota_scopes(user_id=user_id, org_id=None, team_id=None)
        for org_id in orgs:
            await files_repo.lock_quota_scopes(user_id=users[0], org_id=org_id, team_id=None)
        for team_id in teams:
            await files_repo.lock_quota_scopes(user_id=users[0], org_id=None, team_id=team_id)
        locked = []
        refreshed = await read_records(sorted(current))
        for file_id, record in sorted(refreshed.items()):
            previous = current[file_id]
            if any(record.get(field) != previous.get(field) for field in ("user_id", "org_id", "team_id")):
                raise StorageError("generated_file_quota_scope_changed")
            locked.append(record)
        return locked

    @contextlib.asynccontextmanager
    async def _purge_transaction(
        self, selected: dict[str, Any],
    ) -> AsyncIterator[tuple["StorageQuotaService", AuthnzGeneratedFilesRepo, dict[str, Any] | None]]:
        """Reread the selected registration under the publication and quota owner locks."""
        user_id = selected["user_id"]
        ref = selected.get("source_ref")
        if isinstance(ref, str) and is_vn_item_source_ref(selected.get("source_feature") or "", ref):
            transaction = self._vn_item_storage_transaction(user_id=user_id, source_ref=ref)
        else:
            transaction = self.file_export_transaction(user_id)
        async with transaction as (bound, repo):
            current = await bound._locked_generated_file_records(repo, [selected])
            if current and current[0]["uuid"] != selected["uuid"]:
                raise StorageError("Generated file changed during deletion")
            yield bound, repo, current[0] if current else None

    async def purge_generated_files(
        self, records: list[dict[str, Any]], *, trash_only: bool = False, expired_only: bool = False,
    ) -> int:
        """Retire each authorized file independently so a bulk request can safely retry.

        ``expired_only`` skips a file whose owner trashed it or changed its expiry after the scan.
        """
        from tldw_Server_API.app.services.storage_cleanup_service import (
            _mark_tts_history_artifact_deleted,
            remove_unshared_file_bytes,
        )

        if isinstance(self.db_pool, _TransactionBoundPool):
            raise StorageError("Permanent deletion requires an independent commit")
        deleted = 0
        for selected in sorted(records, key=lambda row: row["id"]):
            file_id = selected["id"]
            # Commit a non-restorable trash entry BEFORE any filesystem operation.
            async with self._purge_transaction(selected) as (bound, repo, current):
                if not current:
                    continue
                if expired_only and (current["is_deleted"] or current["expires_at"] != selected["expires_at"]):
                    continue
                if not current["is_deleted"]:
                    if trash_only:
                        raise StorageError("File is no longer in trash")
                    if not await bound._unregister_generated_file_record(repo, current, hard_delete=False):
                        raise StorageError("Could not move generated file to trash")
                if current.get("retention_policy") != RETENTION_POLICY_PURGE_PENDING:
                    await repo.update_file(
                        file_id, user_id=current["user_id"], retention_policy=RETENTION_POLICY_PURGE_PENDING,
                    )

            # If unlink or the final commit fails, the entry remains available for retry.
            async with self._purge_transaction(selected) as (_, repo, pending):
                if not pending:
                    continue
                if not pending["is_deleted"] or pending["retention_policy"] != RETENTION_POLICY_PURGE_PENDING:
                    raise StorageError("File is no longer pending removal")
                await remove_unshared_file_bytes(repo, pending)
                if not await repo.hard_delete_file(file_id):
                    raise StorageError("Could not finalize generated file removal")

            deleted += 1
            if pending["file_category"] == FILE_CATEGORY_TTS_AUDIO:
                await asyncio.to_thread(_mark_tts_history_artifact_deleted, pending["user_id"], file_id)
        return deleted

    async def unregister_generated_file(
        self,
        file_id: int,
        hard_delete: bool = False,
    ) -> bool:
        """
        Unregister a generated file and update storage usage.

        Args:
            file_id: File ID to unregister
            hard_delete: If True, permanently delete; otherwise soft delete

        Returns:
            True if successful
        """
        if not self._initialized:
            await self.initialize()

        files_repo = await self.get_generated_files_repo()

        # Get file info first
        file_record = await files_repo.get_file_by_id(file_id)
        if not file_record:
            return False

        user_id = file_record.get("user_id")
        source_ref = file_record.get("source_ref")
        if source_ref is not None and is_vn_item_source_ref(file_record.get("source_feature") or "", source_ref):
            try:
                async with files_repo.vn_item_transaction(user_id=user_id, source_ref=source_ref) as bound_repo:
                    current = await self._locked_generated_file_records(bound_repo, [file_record])
                    if not current:
                        return False
                    bound_service = copy.copy(self)
                    bound_service.db_pool = bound_repo.db_pool
                    bound_service._quota_db_pool = bound_repo.db_pool
                    bound_service.quota_cache = TTLCache(maxsize=1000, ttl=300)
                    bound_service.storage_cache = TTLCache(maxsize=1000, ttl=600)
                    return await bound_service._unregister_generated_file_record(
                        bound_repo, current[0], hard_delete=hard_delete,
                    )
            finally:
                self.invalidate_user_cache(user_id)
        async with self._accounting_transaction() as bound:
            repo = await bound.get_generated_files_repo()
            current = await bound._locked_generated_file_records(repo, [file_record])
            if not current:
                return False
            return await bound._unregister_generated_file_record(repo, current[0], hard_delete=hard_delete)

    async def _unregister_generated_file_record(
        self, files_repo: AuthnzGeneratedFilesRepo, file_record: dict[str, Any], *, hard_delete: bool,
    ) -> bool:
        """Remove one loaded registration and its usage using this service's pool."""
        file_id = file_record["id"]
        was_deleted = bool(file_record.get("is_deleted"))
        user_id = file_record.get("user_id")
        org_id = file_record.get("org_id")
        team_id = file_record.get("team_id")
        file_size_bytes = file_record.get("file_size_bytes", 0)

        if hard_delete:
            success = await files_repo.hard_delete_file(file_id)
        else:
            success = await files_repo.soft_delete_file(file_id)

        if success and file_size_bytes > 0 and not was_deleted:
            # Update usage counters (subtract)
            await self.update_usage(user_id, file_size_bytes, operation="remove")

            if org_id:
                await self.update_org_usage(org_id, -file_size_bytes)

            if team_id:
                await self.update_team_usage(team_id, -file_size_bytes)

        if success and hard_delete:
            self._unlink_voice_clone_file(file_record)

        return success

    async def unregister_generated_files(
        self,
        file_records: list[dict[str, Any]],
        hard_delete: bool = False,
    ) -> int:
        """Unregister generated files from already-loaded records and update usage in aggregate."""
        if not self._initialized:
            await self.initialize()

        if not file_records:
            return 0
        if not isinstance(self.db_pool, _TransactionBoundPool):
            async with self._accounting_transaction() as bound:
                return await bound.unregister_generated_files(file_records, hard_delete=hard_delete)

        files_repo = await self.get_generated_files_repo()
        current = await self._locked_generated_file_records(files_repo, file_records)

        if hard_delete:
            deleted_records: list[dict[str, Any]] = []
            for file_record in current:
                file_id = file_record.get("id")
                if file_id and await files_repo.hard_delete_file(file_id):
                    deleted_records.append(file_record)
                    self._unlink_voice_clone_file(file_record)
        else:
            active_records = {record["id"]: record for record in current if not bool(record.get("is_deleted"))}
            deleted_ids = await files_repo.bulk_soft_delete(list(active_records))
            deleted_records = [active_records[file_id] for file_id in deleted_ids]

        usage_records = [record for record in deleted_records if not bool(record.get("is_deleted"))]
        await self._apply_generated_file_usage_delta(usage_records, operation="remove")
        return len(deleted_records)

    async def restore_generated_file(
        self,
        file_id: int,
        *,
        file_record: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Restore a generated file and update usage counters in the service layer."""
        if not self._initialized:
            await self.initialize()

        if not isinstance(self.db_pool, _TransactionBoundPool):
            async with self._accounting_transaction() as bound:
                return await bound.restore_generated_file(file_id, file_record=file_record)

        files_repo = await self.get_generated_files_repo()
        file_record = file_record or await files_repo.get_file_by_id(file_id)
        if not file_record:
            return None
        current = await self._locked_generated_file_records(files_repo, [file_record])
        if not current or not current[0].get("is_deleted"):
            return None
        file_record = current[0]

        success = await files_repo.restore_file(file_id)
        if not success:
            return None

        await self._apply_generated_file_usage_delta([file_record], operation="add")
        updated = await files_repo.get_file_by_id(file_id)
        return updated or file_record

    async def get_user_generated_files_usage(self, user_id: int) -> dict[str, Any]:
        """Get detailed usage breakdown for user's generated files."""
        if not self._initialized:
            await self.initialize()

        files_repo = await self.get_generated_files_repo()
        usage = await files_repo.get_user_storage_usage(user_id)

        # Get user quota info
        user_info = await self._get_user_storage_info(user_id)
        if not user_info:
            raise UserNotFoundError(f'User {user_id}')
        if user_info:
            usage["quota_mb"] = await resolved_storage_quota_mb(user_id)
            native = await self.native_usage(user_id)
            usage['native_bytes'] = native['bytes']
            usage['native_mb'] = native['bytes'] / 1048576
            usage['legacy_quota_used_mb'] = float(user_info.get('storage_used_mb', 0))
            usage['quota_used_mb'] = usage['legacy_quota_used_mb'] + usage['native_mb']

        return usage

    async def list_user_generated_files(
        self,
        user_id: int,
        *,
        offset: int = 0,
        limit: int = 50,
        file_category: Optional[str] = None,
        folder_tag: Optional[str] = None,
        search: Optional[str] = None,
        include_deleted: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        """List generated files for a user."""
        if not self._initialized:
            await self.initialize()

        files_repo = await self.get_generated_files_repo()
        return await files_repo.list_files(
            user_id=user_id,
            offset=offset,
            limit=limit,
            file_category=file_category,
            folder_tag=folder_tag,
            search=search,
            include_deleted=include_deleted,
        )

    async def get_user_folders(self, user_id: int) -> list[dict[str, Any]]:
        """List virtual folders for a user."""
        if not self._initialized:
            await self.initialize()

        files_repo = await self.get_generated_files_repo()
        return await files_repo.list_folders(user_id)

    async def recalculate_org_usage(self, org_id: int) -> dict[str, Any]:
        """Recalculate and update org storage usage from generated files."""
        if not self._initialized:
            await self.initialize()

        # Sum all non-deleted files for users in the org
        async with self.db_pool.acquire() as conn:
            if self._is_postgres_backend():
                total_bytes = await conn.fetchval(
                    """
                    SELECT COALESCE(SUM(file_size_bytes), 0)
                    FROM generated_files
                    WHERE org_id = $1 AND is_deleted = FALSE
                    """,
                    org_id,
                )
            else:
                cursor = await conn.execute(
                    """
                    SELECT COALESCE(SUM(file_size_bytes), 0)
                    FROM generated_files
                    WHERE org_id = ? AND is_deleted = 0
                    """,
                    (org_id,),
                )
                row = await cursor.fetchone()
                total_bytes = row[0] if row else 0

        total_mb = total_bytes / (1024 * 1024)
        repo = await self.get_storage_quotas_repo()
        await repo.update_org_used_mb(org_id, total_mb)

        status = await repo.check_quota_status(org_id=org_id)
        logger.info(f"Recalculated org {org_id} usage: {total_mb:.2f}MB")
        return status

    async def recalculate_team_usage(self, team_id: int) -> dict[str, Any]:
        """Recalculate and update team storage usage from generated files."""
        if not self._initialized:
            await self.initialize()

        # Sum all non-deleted files for users in the team
        async with self.db_pool.acquire() as conn:
            if self._is_postgres_backend():
                total_bytes = await conn.fetchval(
                    """
                    SELECT COALESCE(SUM(file_size_bytes), 0)
                    FROM generated_files
                    WHERE team_id = $1 AND is_deleted = FALSE
                    """,
                    team_id,
                )
            else:
                cursor = await conn.execute(
                    """
                    SELECT COALESCE(SUM(file_size_bytes), 0)
                    FROM generated_files
                    WHERE team_id = ? AND is_deleted = 0
                    """,
                    (team_id,),
                )
                row = await cursor.fetchone()
                total_bytes = row[0] if row else 0

        total_mb = total_bytes / (1024 * 1024)
        repo = await self.get_storage_quotas_repo()
        await repo.update_team_used_mb(team_id, total_mb)

        status = await repo.check_quota_status(team_id=team_id)
        logger.info(f"Recalculated team {team_id} usage: {total_mb:.2f}MB")
        return status


# Singleton accessor
_quota_service: Optional[StorageQuotaService] = None


def get_storage_quota_service() -> StorageQuotaService:
    global _quota_service
    if _quota_service is None:
        _quota_service = StorageQuotaService()
    return _quota_service


#######################################################################################################################
#
# Module Functions

# Global instance
_storage_service: Optional[StorageQuotaService] = None
_storage_service_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)


def _get_storage_service_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _storage_service_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _storage_service_locks[loop] = lock
    return lock


async def get_storage_service() -> StorageQuotaService:
    """Get storage service singleton, publishing only after initialize() completes."""
    global _storage_service
    if _storage_service is not None and _storage_service._initialized:
        return _storage_service
    async with _get_storage_service_lock():
        if _storage_service is not None and _storage_service._initialized:
            return _storage_service
        service = _storage_service if _storage_service is not None else StorageQuotaService()
        await service.initialize()
        _storage_service = service
        return _storage_service


async def reset_storage_service() -> None:
    """Reset module-level storage service singletons and release cached state."""
    global _storage_service, _quota_service
    candidates: list[StorageQuotaService] = []
    if _storage_service is not None:
        candidates.append(_storage_service)
    if _quota_service is not None and _quota_service is not _storage_service:
        candidates.append(_quota_service)
    _storage_service = None
    _quota_service = None
    _storage_service_locks.clear()
    for service in candidates:
        with contextlib.suppress(Exception):
            await service.shutdown()


async def reconcile_media_originals_best_effort(
    user_id: int | str | None,
    media_db: Any,
    *,
    context: str = "media_delete",
) -> bool:
    """Reconcile retained media bytes without failing an already-committed delete."""
    if user_id is None:
        return False
    try:
        quota_service = await get_storage_service()
        await quota_service.reconcile_media_originals(int(user_id), media_db)
        return True
    except Exception as exc:  # noqa: BLE001 - permanent delete already committed; quota reconcile is best-effort
        logger.warning(
            "Failed to reconcile retained media bytes after {} for user {}: {}",
            context,
            user_id,
            type(exc).__name__,
        )
        return False


#
# End of storage_quota_service.py
#######################################################################################################################
