"""SQLite configuration DML boundary. No runtime ensure, migration or DDL."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.Evaluations.rate_limit_config_models import (
    AppliedConfigWrite,
    ConfigSnapshot,
    ConfigStoreError,
    EvaluationLimitChange,
    RateLimitConfig,
    ReservedConfigWrite,
    StaleConfigWriteError,
    UserTier,
    config_expired,
)

CONFIG_BUSY_TIMEOUT_MS = 200


def encode_config(config: RateLimitConfig) -> dict[str, Any]:
    """Encode only the immutable canonical configuration contract."""
    return {**asdict(config), "tier": config.tier.value}


def decode_config(data: dict[str, Any]) -> RateLimitConfig:
    """Decode a trusted worker result without retaining mutable payloads."""
    return RateLimitConfig(**{**data, "tier": UserTier(data["tier"])})


class RateLimitConfigRepository:
    """Operate on one explicitly routed and already-provisioned user store."""

    def __init__(self, db_path: str) -> None:
        self.db_path = str(db_path)

    @contextmanager
    def _connection(self, *, write: bool = False):
        """Use finite busy waits; rw never silently creates a missing store."""
        conn = None
        try:
            uri = Path(self.db_path).resolve().as_uri() + ("?mode=rw" if write else "?mode=ro")
            conn = sqlite3.connect(uri, uri=True, timeout=CONFIG_BUSY_TIMEOUT_MS / 1000)
            conn.execute(f"PRAGMA busy_timeout={CONFIG_BUSY_TIMEOUT_MS}")
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            with conn:
                yield conn
        except (sqlite3.Error, OSError, ValueError, TypeError):
            raise ConfigStoreError("Evaluations configuration store unavailable") from None
        finally:
            if conn is not None:
                conn.close()

    def verify_ready(self) -> None:
        """Verify the owned schema without provisioning or mutating it."""
        with self._connection() as conn:
            conn.execute(
                "SELECT user_id, reserved_generation, applied_generation FROM user_rate_limit_config_generations LIMIT 0"
            )
            conn.execute("""SELECT user_id, tier, evaluations_per_minute, batch_evaluations_per_minute,
                evaluations_per_day, total_tokens_per_day, burst_size, expires_at FROM user_rate_limits LIMIT 0""")
            missing = conn.execute("""SELECT 1 FROM user_rate_limits c
                LEFT JOIN user_rate_limit_config_generations g ON c.user_id=g.user_id
                WHERE g.user_id IS NULL LIMIT 1""").fetchone()
            if missing:
                raise ConfigStoreError("Evaluations configuration migration required")

    def _read(self, conn: sqlite3.Connection, user_id: str) -> ConfigSnapshot:
        """Read counters and configuration inside the caller's transaction."""
        generations = conn.execute(
            """SELECT reserved_generation, applied_generation
            FROM user_rate_limit_config_generations WHERE user_id=?""",
            (user_id,),
        ).fetchone()
        row = conn.execute(
            """SELECT tier, evaluations_per_minute, batch_evaluations_per_minute,
            evaluations_per_day, total_tokens_per_day, burst_size, expires_at
            FROM user_rate_limits WHERE user_id=?""",
            (user_id,),
        ).fetchone()
        if row and not generations:
            raise ConfigStoreError("Evaluations configuration migration required")
        reserved, applied = generations or (0, 0)
        config = RateLimitConfig(UserTier(row[0]), *row[1:6]) if row else None
        return ConfigSnapshot(config, reserved, applied, row[6] if row else None)

    def read(self, user_id: str) -> ConfigSnapshot:
        """Return one paired snapshot, distinguishing absence from baseline0."""
        with self._connection() as conn:
            return self._read(conn, user_id)

    def reserve(self, user_id: str, changes: tuple[EvaluationLimitChange, ...]) -> ReservedConfigWrite:
        """Commit one token without publishing any configuration row."""
        with self._connection(write=True) as conn:
            self._read(conn, user_id)
            conn.execute(
                """INSERT INTO user_rate_limit_config_generations
                (user_id, reserved_generation, applied_generation) VALUES (?, 0, 0)
                ON CONFLICT(user_id) DO NOTHING""",
                (user_id,),
            )
            advanced = conn.execute(
                """UPDATE user_rate_limit_config_generations
                SET reserved_generation=reserved_generation+1
                WHERE user_id=? AND reserved_generation < 9223372036854775807""",
                (user_id,),
            )
            if advanced.rowcount != 1:
                raise ConfigStoreError("Evaluations configuration generation exhausted")
            generation = conn.execute(
                """SELECT reserved_generation FROM user_rate_limit_config_generations
                WHERE user_id=?""",
                (user_id,),
            ).fetchone()[0]
        return ReservedConfigWrite(user_id, generation, changes)

    def apply(
        self,
        reserved: ReservedConfigWrite,
        *,
        intent: str,
        config: RateLimitConfig,
        expires_at: str | None = None,
    ) -> AppliedConfigWrite:
        """Conditionally merge/write all owned fields and advance applied atomically."""
        if intent not in {"limits", "tier", "default", "expiry"}:
            raise ConfigStoreError("Invalid evaluations configuration operation")
        with self._connection(write=True) as conn:
            state = self._read(conn, reserved.user_id)
            if state.reserved_generation != reserved.generation or state.applied_generation >= reserved.generation:
                raise StaleConfigWriteError("Evaluations configuration reservation superseded")
            # Automatic writers recheck current intent, not the parent's old read.
            if state.config is not None and (
                intent == "default" or (intent == "expiry" and not config_expired(state.expires_at))
            ):
                return AppliedConfigWrite(state.applied_generation, state.config)
            if intent == "limits":
                config = state.config or config
                expires_at = state.expires_at
                for change in reserved.changes:
                    config = replace(config, **{change.field: change.value})
            elif intent in {"default", "expiry"}:
                expires_at = None
            conn.execute(
                """INSERT INTO user_rate_limits
                (user_id, tier, evaluations_per_minute, batch_evaluations_per_minute,
                 evaluations_per_day, total_tokens_per_day, burst_size, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET tier=excluded.tier,
                    evaluations_per_minute=excluded.evaluations_per_minute,
                    batch_evaluations_per_minute=excluded.batch_evaluations_per_minute,
                    evaluations_per_day=excluded.evaluations_per_day,
                    total_tokens_per_day=excluded.total_tokens_per_day,
                    burst_size=excluded.burst_size, expires_at=excluded.expires_at,
                    updated_at=CURRENT_TIMESTAMP""",
                (
                    reserved.user_id,
                    config.tier.value,
                    config.evaluations_per_minute,
                    config.batch_evaluations_per_minute,
                    config.evaluations_per_day,
                    config.total_tokens_per_day,
                    config.burst_size,
                    expires_at,
                ),
            )
            advanced = conn.execute(
                """UPDATE user_rate_limit_config_generations SET applied_generation=?
                WHERE user_id=? AND reserved_generation=? AND applied_generation < ?""",
                (
                    reserved.generation,
                    reserved.user_id,
                    reserved.generation,
                    reserved.generation,
                ),
            )
            if advanced.rowcount != 1:
                raise StaleConfigWriteError("Evaluations configuration reservation superseded")
        return AppliedConfigWrite(reserved.generation, config)


def run_config_operation(operation: str, payload: dict[str, Any]) -> Any:
    """Execute exactly one child-owned operation; never provisions schema."""
    repo = RateLimitConfigRepository(payload["db_path"])
    if operation == "verify":
        repo.verify_ready()
        return None
    user_id = payload["user_id"]
    if operation == "read":
        state = repo.read(user_id)
        return {
            "config": encode_config(state.config) if state.config else None,
            "reserved_generation": state.reserved_generation,
            "applied_generation": state.applied_generation,
            "expires_at": state.expires_at,
        }
    changes = tuple(EvaluationLimitChange(**change) for change in payload.get("changes", ()))
    if operation == "reserve":
        return repo.reserve(user_id, changes).generation
    if operation == "apply":
        token = ReservedConfigWrite(user_id, payload["generation"], changes)
        result = repo.apply(
            token,
            intent=payload["intent"],
            config=decode_config(payload["config"]),
            expires_at=payload.get("expires_at"),
        )
        return {"generation": result.generation, "config": encode_config(result.config)}
    raise ConfigStoreError("Invalid evaluations configuration operation")
