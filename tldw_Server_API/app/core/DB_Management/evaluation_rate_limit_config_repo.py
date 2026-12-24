"""Transactional SQLite boundary for evaluation entitlements, never usage."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import astuple, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import time


@dataclass(frozen=True)
class StoredRateLimitConfig:
    tier: str
    evaluations_per_minute: int
    batch_evaluations_per_minute: int
    evaluations_per_day: int
    total_tokens_per_day: int
    burst_size: int
    expires_at: str | None

    def active(self, now: float) -> bool:
        """Legacy malformed timestamps have no enforceable expiration."""
        if not self.expires_at:
            return True
        try:
            expiry = datetime.fromisoformat(self.expires_at)
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
            return expiry.timestamp() > now
        except (TypeError, ValueError, OverflowError, OSError):
            return True


@dataclass(frozen=True)
class ConfigState:
    config: StoredRateLimitConfig | None
    reserved_generation: int
    applied_generation: int
    reserved_until: float = field(default=0, compare=False)


class RateLimitConfigRepository:
    """Explicit reservations have priority over lazy creation and expiry."""

    def __init__(self, db_path: str):
        self.db_path = str(Path(db_path).resolve())

    @contextmanager
    def _transaction(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        uri = Path(self.db_path).resolve().as_uri() + ("?mode=rw" if write else "?mode=ro")
        with closing(sqlite3.connect(uri, uri=True, timeout=0.2)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn

    def verify_ready(self) -> None:
        with self._transaction() as conn:
            if conn.execute("""SELECT 1 FROM user_rate_limits l LEFT JOIN user_rate_limit_config_generations g
                USING(user_id) WHERE g.reserved_until IS NULL LIMIT 1""").fetchone():
                raise RuntimeError("Incomplete entitlement ledger")

    @staticmethod
    def _read(conn: sqlite3.Connection, user_id: str) -> ConfigState:
        meta = conn.execute(
            """SELECT reserved_generation,applied_generation,reserved_until
            FROM user_rate_limit_config_generations WHERE user_id=?""",
            (user_id,),
        ).fetchone()
        row = conn.execute(
            """SELECT tier,evaluations_per_minute,batch_evaluations_per_minute,
            evaluations_per_day,total_tokens_per_day,burst_size,expires_at FROM user_rate_limits WHERE user_id=?""",
            (user_id,),
        ).fetchone()
        if row and not meta:
            raise RuntimeError("Missing entitlement generation")
        reserved, applied, until = meta or (0, 0, 0)
        return ConfigState(StoredRateLimitConfig(*row) if row else None, reserved, applied, until)

    def read(self, user_id: str) -> ConfigState:
        with self._transaction() as conn:
            return self._read(conn, user_id)

    @staticmethod
    def _reserve(conn: sqlite3.Connection, user_id: str, state: ConfigState) -> int:
        n = state.reserved_generation + 1
        if n > 2**63 - 1:
            raise OverflowError("Entitlement generation exhausted")
        conn.execute(
            """INSERT INTO user_rate_limit_config_generations(user_id,reserved_generation,reserved_until)
            VALUES(?,?,?) ON CONFLICT(user_id) DO UPDATE SET reserved_generation=excluded.reserved_generation,
            reserved_until=excluded.reserved_until""",
            (user_id, n, time() + 10),
        )
        return n

    def reserve(self, user_id: str) -> int:
        with self._transaction(True) as conn:
            return self._reserve(conn, user_id, self._read(conn, user_id))

    @staticmethod
    def _store(conn: sqlite3.Connection, user_id: str, n: int, config: StoredRateLimitConfig) -> ConfigState:
        conn.execute(
            """INSERT INTO user_rate_limits(user_id,tier,evaluations_per_minute,batch_evaluations_per_minute,
            evaluations_per_day,total_tokens_per_day,burst_size,expires_at) VALUES(?,?,?,?,?,?,?,?)
            ON CONFLICT(user_id) DO UPDATE SET tier=excluded.tier,evaluations_per_minute=excluded.evaluations_per_minute,
            batch_evaluations_per_minute=excluded.batch_evaluations_per_minute,evaluations_per_day=excluded.evaluations_per_day,
            total_tokens_per_day=excluded.total_tokens_per_day,burst_size=excluded.burst_size,
            expires_at=excluded.expires_at,updated_at=CURRENT_TIMESTAMP""",
            (user_id, *astuple(config)),
        )
        result = conn.execute(
            """UPDATE user_rate_limit_config_generations SET applied_generation=?,reserved_until=0
            WHERE user_id=? AND reserved_generation=? AND applied_generation<?""",
            (n, user_id, n, n),
        )
        if result.rowcount != 1:
            raise RuntimeError("Entitlement reservation lost")
        return ConfigState(config, n, n)

    def apply(self, user_id: str, n: int, config: StoredRateLimitConfig) -> ConfigState | None:
        with self._transaction(True) as conn:
            state = self._read(conn, user_id)
            if state.reserved_generation != n or state.applied_generation >= n or state.reserved_until <= time():
                return None
            return self._store(conn, user_id, n, config)

    def ensure(self, user_id: str, free: StoredRateLimitConfig) -> ConfigState | None:
        """Recheck the committed grant under the write lock before resetting."""
        with self._transaction(True) as conn:
            state = self._read(conn, user_id)
            now = time()
            if state.config and state.config.active(now):
                return state
            if state.reserved_until > now:
                return None
            return self._store(conn, user_id, self._reserve(conn, user_id, state), free)
