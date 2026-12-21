"""
billing_repo.py

Repository for billing-related database operations.
Handles subscription plans, org subscriptions, payment history, and billing audit logs.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import fetch_all, fetch_one
from tldw_Server_API.app.core.Billing.plan_limits import get_plan_limits


@dataclass
class AuthnzBillingRepo:
    """Repository for billing operations."""

    db_pool: DatabasePool

    def _is_postgres(self, conn: Any | None = None) -> bool:
        """Detect whether the current AuthNZ backend is PostgreSQL.

        Relies on the DatabasePool backend configuration rather than
        per-connection heuristics.
        """
        return getattr(self.db_pool, "pool", None) is not None

    async def has_admin_billing_tables(self) -> bool:
        """Detect hosted billing while letting partially provisioned schemas report errors."""
        if self._is_postgres():
            query = """
                SELECT COALESCE(to_regclass('org_subscriptions'),
                                to_regclass('subscription_plans'),
                                to_regclass('billing_audit_log')) IS NOT NULL
            """
        else:
            query = """
                SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view')
                  AND name COLLATE NOCASE IN ('org_subscriptions', 'subscription_plans', 'billing_audit_log')
                LIMIT 1
            """
        return bool(await self.db_pool.fetchval(query))

    @staticmethod
    def _row_to_dict(cursor, row: tuple) -> dict[str, Any]:
        """Convert a SQLite row tuple to a dict using cursor.description."""
        if row is None:
            return {}
        return {col[0]: row[idx] for idx, col in enumerate(cursor.description)}

    @staticmethod
    def _rows_to_dicts(cursor, rows: list[tuple]) -> list[dict[str, Any]]:
        """Convert multiple SQLite row tuples to dicts using cursor.description."""
        if not rows:
            return []
        columns = [col[0] for col in cursor.description]
        return [{columns[idx]: val for idx, val in enumerate(row)} for row in rows]

    @staticmethod
    def _normalize_storage_limits(limits: dict[str, Any]) -> dict[str, Any]:
        """Normalize storage limit keys to storage_mb."""
        if not limits:
            return limits

        normalized = dict(limits)
        if "storage_mb" in normalized:
            normalized.pop("storage_gb", None)
            return normalized

        if "storage_gb" in normalized:
            try:
                storage_mb = int(float(normalized["storage_gb"]) * 1024)
                normalized["storage_mb"] = storage_mb
            except (TypeError, ValueError):
                pass
            normalized.pop("storage_gb", None)

        return normalized

    # =========================================================================
    # Subscription Plans
    # =========================================================================

    async def list_plans(
        self,
        *,
        active_only: bool = True,
        public_only: bool = True,
    ) -> list[dict[str, Any]]:
        """
        List subscription plans.

        Args:
            active_only: Only return active plans
            public_only: Only return publicly visible plans

        Returns:
            List of plan dicts with parsed limits_json
        """
        conditions = []
        if active_only:
            conditions.append("is_active = 1" if not self._is_postgres() else "is_active = TRUE")
        if public_only:
            conditions.append("is_public = 1" if not self._is_postgres() else "is_public = TRUE")

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    list_plans_sql_template = """
                        SELECT id, name, display_name, description, stripe_product_id, stripe_price_id,
                               stripe_price_id_yearly, price_usd_monthly, price_usd_yearly, limits_json, is_active,
                               is_public,
                               sort_order, created_at
                        FROM subscription_plans
                        {where_clause}
                        ORDER BY sort_order ASC, created_at ASC
                        """
                    list_plans_sql = list_plans_sql_template.format_map(locals())  # nosec B608
                    rows = await conn.fetch(
                        list_plans_sql
                    )
                    return [self._plan_row_to_dict(dict(r)) for r in rows]
                else:
                    list_plans_sql_template = """
                        SELECT id, name, display_name, description, stripe_product_id, stripe_price_id,
                               stripe_price_id_yearly, price_usd_monthly, price_usd_yearly, limits_json, is_active,
                               is_public,
                               sort_order, created_at
                        FROM subscription_plans
                        {where_clause}
                        ORDER BY sort_order ASC, created_at ASC
                        """
                    list_plans_sql = list_plans_sql_template.format_map(locals())  # nosec B608
                    cur = await conn.execute(
                        list_plans_sql
                    )
                    rows = await cur.fetchall()
                    row_dicts = self._rows_to_dicts(cur, rows)
                    # Convert bool fields for SQLite (stored as 0/1)
                    for rd in row_dicts:
                        rd["is_active"] = bool(rd.get("is_active"))
                        rd["is_public"] = bool(rd.get("is_public"))
                    return [self._plan_row_to_dict(rd) for rd in row_dicts]
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.list_plans failed: {exc}")
            raise

    async def get_plan_by_name(self, name: str) -> dict[str, Any] | None:
        """Get a subscription plan by name."""
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    row = await conn.fetchrow(
                        """
                        SELECT id, name, display_name, description, stripe_product_id, stripe_price_id,
                               stripe_price_id_yearly, price_usd_monthly, price_usd_yearly, limits_json, is_active,
                               is_public,
                               sort_order, created_at
                        FROM subscription_plans
                        WHERE name = $1
                        """,
                        name,
                    )
                    return self._plan_row_to_dict(dict(row)) if row else None
                else:
                    cur = await conn.execute(
                        """
                        SELECT id, name, display_name, description, stripe_product_id, stripe_price_id,
                               stripe_price_id_yearly, price_usd_monthly, price_usd_yearly, limits_json, is_active,
                               is_public,
                               sort_order, created_at
                        FROM subscription_plans
                        WHERE name = ?
                        """,
                        (name,),
                    )
                    row = await cur.fetchone()
                    if not row:
                        return None
                    row_dict = self._row_to_dict(cur, row)
                    row_dict["is_active"] = bool(row_dict.get("is_active"))
                    row_dict["is_public"] = bool(row_dict.get("is_public"))
                    return self._plan_row_to_dict(row_dict)
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.get_plan_by_name failed: {exc}")
            raise

    async def get_plan_by_stripe_price_id(self, price_id: str) -> dict[str, Any] | None:
        """Get a subscription plan by its Stripe price ID."""
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    row = await conn.fetchrow(
                        """
                        SELECT id, name, display_name, description, stripe_product_id, stripe_price_id,
                               stripe_price_id_yearly, price_usd_monthly, price_usd_yearly, limits_json, is_active,
                               is_public,
                               sort_order, created_at
                        FROM subscription_plans
                        WHERE stripe_price_id = $1 OR stripe_price_id_yearly = $1
                        """,
                        price_id,
                    )
                    return self._plan_row_to_dict(dict(row)) if row else None
                else:
                    cur = await conn.execute(
                        """
                        SELECT id, name, display_name, description, stripe_product_id, stripe_price_id,
                               stripe_price_id_yearly, price_usd_monthly, price_usd_yearly, limits_json, is_active,
                               is_public,
                               sort_order, created_at
                        FROM subscription_plans
                        WHERE stripe_price_id = ? OR stripe_price_id_yearly = ?
                        """,
                        (price_id, price_id),
                    )
                    row = await cur.fetchone()
                    if not row:
                        return None
                    row_dict = self._row_to_dict(cur, row)
                    row_dict["is_active"] = bool(row_dict.get("is_active"))
                    row_dict["is_public"] = bool(row_dict.get("is_public"))
                    return self._plan_row_to_dict(row_dict)
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.get_plan_by_stripe_price_id failed: {exc}")
            raise

    async def get_plan_by_stripe_product_id(self, product_id: str) -> dict[str, Any] | None:
        """Get a subscription plan by its Stripe product ID."""
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    row = await conn.fetchrow(
                        """
                        SELECT id, name, display_name, description, stripe_product_id, stripe_price_id,
                               stripe_price_id_yearly, price_usd_monthly, price_usd_yearly, limits_json, is_active,
                               is_public,
                               sort_order, created_at
                        FROM subscription_plans
                        WHERE stripe_product_id = $1
                        """,
                        product_id,
                    )
                    return self._plan_row_to_dict(dict(row)) if row else None
                else:
                    cur = await conn.execute(
                        """
                        SELECT id, name, display_name, description, stripe_product_id, stripe_price_id,
                               stripe_price_id_yearly, price_usd_monthly, price_usd_yearly, limits_json, is_active,
                               is_public,
                               sort_order, created_at
                        FROM subscription_plans
                        WHERE stripe_product_id = ?
                        """,
                        (product_id,),
                    )
                    row = await cur.fetchone()
                    if not row:
                        return None
                    row_dict = self._row_to_dict(cur, row)
                    row_dict["is_active"] = bool(row_dict.get("is_active"))
                    row_dict["is_public"] = bool(row_dict.get("is_public"))
                    return self._plan_row_to_dict(row_dict)
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.get_plan_by_stripe_product_id failed: {exc}")
            raise

    async def get_plan_by_id(self, plan_id: int) -> dict[str, Any] | None:
        """Get a subscription plan by ID."""
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    row = await conn.fetchrow(
                        """
                        SELECT id, name, display_name, description, stripe_product_id, stripe_price_id,
                               stripe_price_id_yearly, price_usd_monthly, price_usd_yearly, limits_json, is_active,
                               is_public,
                               sort_order, created_at
                        FROM subscription_plans WHERE id = $1
                        """,
                        plan_id,
                    )
                    return self._plan_row_to_dict(dict(row)) if row else None
                else:
                    cur = await conn.execute(
                        """
                        SELECT id, name, display_name, description, stripe_product_id, stripe_price_id,
                               stripe_price_id_yearly, price_usd_monthly, price_usd_yearly, limits_json, is_active,
                               is_public,
                               sort_order, created_at
                        FROM subscription_plans WHERE id = ?
                        """,
                        (plan_id,),
                    )
                    row = await cur.fetchone()
                    if not row:
                        return None
                    row_dict = self._row_to_dict(cur, row)
                    row_dict["is_active"] = bool(row_dict.get("is_active"))
                    row_dict["is_public"] = bool(row_dict.get("is_public"))
                    return self._plan_row_to_dict(row_dict)
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.get_plan_by_id failed: {exc}")
            raise

    def _plan_row_to_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        """Convert plan row to dict with parsed limits."""
        result = dict(row)
        if result.get("limits_json"):
            try:
                if isinstance(result["limits_json"], str):
                    result["limits"] = json.loads(result["limits_json"])
                else:
                    result["limits"] = result["limits_json"]
            except (json.JSONDecodeError, TypeError):
                result["limits"] = {}
        else:
            result["limits"] = {}
        result["limits"] = self._normalize_storage_limits(result["limits"])
        return result

    # =========================================================================
    # Organization Subscriptions
    # =========================================================================

    async def get_org_subscription(self, org_id: int) -> dict[str, Any] | None:
        """Get the subscription for an organization."""
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    row = await conn.fetchrow(
                        """
                        SELECT os.id, os.org_id, os.plan_id, os.stripe_customer_id, os.stripe_subscription_id,
                               os.stripe_subscription_status, os.billing_cycle, os.current_period_start,
                               os.current_period_end, os.status, os.trial_end, os.cancel_at_period_end,
                               os.custom_limits_json,
                               os.created_at, sp.name as plan_name, sp.display_name as plan_display_name,
                               sp.limits_json as plan_limits_json
                        FROM org_subscriptions os
                        JOIN subscription_plans sp ON os.plan_id = sp.id
                        WHERE os.org_id = $1
                        """,
                        org_id,
                    )
                    return self._subscription_row_to_dict(dict(row)) if row else None
                else:
                    cur = await conn.execute(
                        """
                        SELECT os.id, os.org_id, os.plan_id, os.stripe_customer_id, os.stripe_subscription_id,
                               os.stripe_subscription_status, os.billing_cycle, os.current_period_start,
                               os.current_period_end, os.status, os.trial_end, os.cancel_at_period_end,
                               os.custom_limits_json,
                               os.created_at, sp.name as plan_name, sp.display_name as plan_display_name,
                               sp.limits_json as plan_limits_json
                        FROM org_subscriptions os
                        JOIN subscription_plans sp ON os.plan_id = sp.id
                        WHERE os.org_id = ?
                        """,
                        (org_id,),
                    )
                    row = await cur.fetchone()
                    if not row:
                        return None
                    return self._subscription_row_to_dict(self._row_to_dict(cur, row))
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.get_org_subscription failed: {exc}")
            raise

    async def create_org_subscription(
        self,
        *,
        org_id: int,
        plan_id: int,
        stripe_customer_id: str | None = None,
        stripe_subscription_id: str | None = None,
        billing_cycle: str = "monthly",
        status: str = "active",
        trial_days: int | None = None,
    ) -> dict[str, Any]:
        """Create a subscription for an organization."""
        trial_end = None
        if trial_days:
            trial_end = datetime.now(timezone.utc) + timedelta(days=trial_days)

        try:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres(conn):
                    row = await conn.fetchrow(
                        """
                        INSERT INTO org_subscriptions (org_id, plan_id, stripe_customer_id, stripe_subscription_id,
                                                       billing_cycle, status, trial_end)
                        VALUES ($1, $2, $3, $4, $5, $6, $7)
                        ON CONFLICT (org_id) DO UPDATE SET
                            plan_id = EXCLUDED.plan_id,
                            stripe_customer_id = EXCLUDED.stripe_customer_id,
                            stripe_subscription_id = EXCLUDED.stripe_subscription_id,
                            billing_cycle = EXCLUDED.billing_cycle,
                            status = EXCLUDED.status,
                            trial_end = EXCLUDED.trial_end
                        RETURNING id, org_id, plan_id, stripe_customer_id, stripe_subscription_id,
                                  stripe_subscription_status, billing_cycle, current_period_start,
                                  current_period_end, status, trial_end, cancel_at_period_end,
                                  custom_limits_json, created_at
                        """,
                        org_id, plan_id, stripe_customer_id, stripe_subscription_id,
                        billing_cycle, status, trial_end,
                    )
                    return dict(row)
                else:
                    await conn.execute(
                        """
                        INSERT INTO org_subscriptions (org_id, plan_id, stripe_customer_id, stripe_subscription_id,
                                                       billing_cycle, status, trial_end)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT (org_id) DO UPDATE SET
                            plan_id = excluded.plan_id,
                            stripe_customer_id = excluded.stripe_customer_id,
                            stripe_subscription_id = excluded.stripe_subscription_id,
                            billing_cycle = excluded.billing_cycle,
                            status = excluded.status,
                            trial_end = excluded.trial_end
                        """,
                        (org_id, plan_id, stripe_customer_id, stripe_subscription_id,
                         billing_cycle, status, trial_end.isoformat() if trial_end else None),
                    )
                    cur = await conn.execute(
                        "SELECT id, org_id, plan_id, stripe_customer_id, stripe_subscription_id, "
                        "stripe_subscription_status, billing_cycle, current_period_start, "
                        "current_period_end, status, trial_end, custom_limits_json, created_at "
                        "FROM org_subscriptions WHERE org_id = ?",
                        (org_id,),
                    )
                    row = await cur.fetchone()
                    return self._row_to_dict(cur, row)
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.create_org_subscription failed: {exc}")
            raise

    async def update_org_subscription(
        self,
        org_id: int,
        **updates: Any,
    ) -> dict[str, Any] | None:
        """Update an organization's subscription."""
        if not updates:
            return await self.get_org_subscription(org_id)

        # Handle special cases
        if "custom_limits" in updates:
            updates["custom_limits_json"] = json.dumps(updates.pop("custom_limits"))

        allowed_fields = {
            "plan_id", "stripe_customer_id", "stripe_subscription_id",
            "stripe_subscription_status", "billing_cycle", "current_period_start",
            "current_period_end", "status", "trial_end", "cancel_at_period_end", "custom_limits_json",
        }
        updates = {k: v for k, v in updates.items() if k in allowed_fields}

        if not updates:
            return await self.get_org_subscription(org_id)

        # SECURITY: Verify column names are in the allowed whitelist before dynamic SQL.
        if any(k not in allowed_fields for k in updates):
            raise ValueError("Invalid column name in updates")

        try:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres(conn):
                    set_clause = ", ".join(f"{k} = ${i+2}" for i, k in enumerate(updates.keys()))
                    params = [org_id] + list(updates.values())
                    await conn.execute(
                        f"UPDATE org_subscriptions SET {set_clause} WHERE org_id = $1",  # nosec B608
                        *params,
                    )
                else:
                    set_clause = ", ".join(f"{k} = ?" for k in updates)
                    params = list(updates.values()) + [org_id]
                    await conn.execute(
                        f"UPDATE org_subscriptions SET {set_clause} WHERE org_id = ?",  # nosec B608
                        tuple(params),
                    )

            return await self.get_org_subscription(org_id)
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.update_org_subscription failed: {exc}")
            raise

    async def get_subscription_by_stripe_customer(self, stripe_customer_id: str) -> dict[str, Any] | None:
        """Get subscription by Stripe customer ID."""
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    row = await conn.fetchrow(
                        "SELECT org_id FROM org_subscriptions WHERE stripe_customer_id = $1",
                        stripe_customer_id,
                    )
                    if row:
                        return await self.get_org_subscription(row["org_id"])
                    return None
                else:
                    cur = await conn.execute(
                        "SELECT org_id FROM org_subscriptions WHERE stripe_customer_id = ?",
                        (stripe_customer_id,),
                    )
                    row = await cur.fetchone()
                    if row:
                        return await self.get_org_subscription(row[0])
                    return None
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.get_subscription_by_stripe_customer failed: {exc}")
            raise

    def _subscription_row_to_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        """Convert subscription row to dict with parsed limits."""
        result = dict(row)
        # Parse custom limits
        if result.get("custom_limits_json"):
            try:
                if isinstance(result["custom_limits_json"], str):
                    result["custom_limits"] = json.loads(result["custom_limits_json"])
                else:
                    result["custom_limits"] = result["custom_limits_json"]
            except (json.JSONDecodeError, TypeError):
                result["custom_limits"] = {}
        else:
            result["custom_limits"] = {}
        result["custom_limits"] = self._normalize_storage_limits(result["custom_limits"])

        # Parse plan limits
        if result.get("plan_limits_json"):
            try:
                if isinstance(result["plan_limits_json"], str):
                    result["plan_limits"] = json.loads(result["plan_limits_json"])
                else:
                    result["plan_limits"] = result["plan_limits_json"]
            except (json.JSONDecodeError, TypeError):
                result["plan_limits"] = {}
        else:
            result["plan_limits"] = {}
        result["plan_limits"] = self._normalize_storage_limits(result["plan_limits"])

        # Merge limits: custom overrides plan
        result["effective_limits"] = {**result["plan_limits"], **result["custom_limits"]}
        return result

    async def list_all_subscriptions(self) -> list[dict[str, Any]]:
        """List all org subscriptions with plan details for analytics."""
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    rows = await conn.fetch(
                        """
                        SELECT os.id, os.org_id, os.plan_id, os.stripe_customer_id,
                               os.stripe_subscription_id, os.stripe_subscription_status,
                               os.billing_cycle, os.current_period_start,
                               os.current_period_end, os.status, os.trial_end,
                               os.cancel_at_period_end, os.custom_limits_json,
                               os.created_at,
                               sp.name as plan_name, sp.display_name as plan_display_name,
                               sp.price_usd_monthly, sp.price_usd_yearly,
                               sp.limits_json as plan_limits_json
                        FROM org_subscriptions os
                        JOIN subscription_plans sp ON os.plan_id = sp.id
                        ORDER BY os.created_at DESC
                        """
                    )
                    return [self._subscription_row_to_dict(dict(r)) for r in rows]
                else:
                    cur = await conn.execute(
                        """
                        SELECT os.id, os.org_id, os.plan_id, os.stripe_customer_id,
                               os.stripe_subscription_id, os.stripe_subscription_status,
                               os.billing_cycle, os.current_period_start,
                               os.current_period_end, os.status, os.trial_end,
                               os.cancel_at_period_end, os.custom_limits_json,
                               os.created_at,
                               sp.name as plan_name, sp.display_name as plan_display_name,
                               sp.price_usd_monthly, sp.price_usd_yearly,
                               sp.limits_json as plan_limits_json
                        FROM org_subscriptions os
                        JOIN subscription_plans sp ON os.plan_id = sp.id
                        ORDER BY os.created_at DESC
                        """
                    )
                    rows = await cur.fetchall()
                    row_dicts = self._rows_to_dicts(cur, rows)
                    return [self._subscription_row_to_dict(rd) for rd in row_dicts]
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.list_all_subscriptions failed: {exc}")
            raise

    async def list_subscriptions(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Page org subscriptions with SQL-side filtering.

        Args:
            status: Only return subscriptions with this status (case-insensitive).
            limit: Page size.
            offset: Page offset.

        Returns:
            Tuple of (subscription dicts with plan details and org name, total
            matching rows). Filtering, ordering and paging all happen in SQL;
            org names are resolved via a LEFT JOIN in the same query.
        """
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    rows = await conn.fetch(
                        """
                        SELECT os.id, os.org_id, os.plan_id, os.stripe_customer_id,
                               os.stripe_subscription_id, os.stripe_subscription_status,
                               os.billing_cycle, os.current_period_start,
                               os.current_period_end, os.status, os.trial_end,
                               os.cancel_at_period_end, os.custom_limits_json,
                               os.created_at,
                               sp.name as plan_name, sp.display_name as plan_display_name,
                               sp.price_usd_monthly, sp.price_usd_yearly,
                               sp.limits_json as plan_limits_json,
                               o.name as org_name
                        FROM org_subscriptions os
                        JOIN subscription_plans sp ON os.plan_id = sp.id
                        LEFT JOIN organizations o ON os.org_id = o.id
                        WHERE ($1::text IS NULL OR lower(os.status) = lower($1))
                        ORDER BY os.created_at DESC
                        LIMIT $2 OFFSET $3
                        """,
                        status, limit, offset,
                    )
                    total = await conn.fetchval(
                        "SELECT COUNT(*) FROM org_subscriptions os"
                        " WHERE ($1::text IS NULL OR lower(os.status) = lower($1))",
                        status,
                    )
                    return (
                        [self._subscription_row_to_dict(dict(r)) for r in rows],
                        int(total or 0),
                    )
                else:
                    cur = await conn.execute(
                        """
                        SELECT os.id, os.org_id, os.plan_id, os.stripe_customer_id,
                               os.stripe_subscription_id, os.stripe_subscription_status,
                               os.billing_cycle, os.current_period_start,
                               os.current_period_end, os.status, os.trial_end,
                               os.cancel_at_period_end, os.custom_limits_json,
                               os.created_at,
                               sp.name as plan_name, sp.display_name as plan_display_name,
                               sp.price_usd_monthly, sp.price_usd_yearly,
                               sp.limits_json as plan_limits_json,
                               o.name as org_name
                        FROM org_subscriptions os
                        JOIN subscription_plans sp ON os.plan_id = sp.id
                        LEFT JOIN organizations o ON os.org_id = o.id
                        WHERE (? IS NULL OR lower(os.status) = lower(?))
                        ORDER BY os.created_at DESC
                        LIMIT ? OFFSET ?
                        """,
                        (status, status, limit, offset),
                    )
                    rows = await cur.fetchall()
                    cur2 = await conn.execute(
                        "SELECT COUNT(*) FROM org_subscriptions os"
                        " WHERE (? IS NULL OR lower(os.status) = lower(?))",
                        (status, status),
                    )
                    total_row = await cur2.fetchone()
                    return (
                        [self._subscription_row_to_dict(rd) for rd in self._rows_to_dicts(cur, rows)],
                        int(total_row[0]) if total_row else 0,
                    )
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.list_subscriptions failed: {exc}")
            raise

    async def get_overview(self) -> dict[str, Any]:
        """Aggregate subscription counts by status and monthly recurring revenue.

        MRR is the sum of the active subscriptions' plan monthly price
        (``subscription_plans.price_usd_monthly``, the revenue column the
        subscription model exposes); ``org_subscriptions`` itself carries no
        cost column.
        """
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    row = await conn.fetchrow(
                        """
                        SELECT
                          COALESCE(SUM(CASE WHEN os.status = 'active'
                                            THEN COALESCE(sp.price_usd_monthly, 0)
                                            ELSE 0 END), 0) AS mrr,
                          COUNT(*) FILTER (WHERE os.status = 'active') AS active_subscriptions,
                          COUNT(*) FILTER (WHERE os.status = 'canceled') AS canceled_subscriptions,
                          COUNT(*) FILTER (WHERE os.status = 'past_due') AS past_due_subscriptions
                        FROM org_subscriptions os
                        LEFT JOIN subscription_plans sp ON os.plan_id = sp.id
                        """
                    )
                    if not row:
                        return {
                            "mrr": 0.0,
                            "active_subscriptions": 0,
                            "canceled_subscriptions": 0,
                            "past_due_subscriptions": 0,
                        }
                    return {
                        "mrr": float(row["mrr"] or 0),
                        "active_subscriptions": int(row["active_subscriptions"] or 0),
                        "canceled_subscriptions": int(row["canceled_subscriptions"] or 0),
                        "past_due_subscriptions": int(row["past_due_subscriptions"] or 0),
                    }
                else:
                    cur = await conn.execute(
                        """
                        SELECT
                          COALESCE(SUM(CASE WHEN os.status = 'active'
                                            THEN COALESCE(sp.price_usd_monthly, 0)
                                            ELSE 0 END), 0) AS mrr,
                          SUM(CASE WHEN os.status = 'active' THEN 1 ELSE 0 END) AS active_subscriptions,
                          SUM(CASE WHEN os.status = 'canceled' THEN 1 ELSE 0 END) AS canceled_subscriptions,
                          SUM(CASE WHEN os.status = 'past_due' THEN 1 ELSE 0 END) AS past_due_subscriptions
                        FROM org_subscriptions os
                        LEFT JOIN subscription_plans sp ON os.plan_id = sp.id
                        """
                    )
                    row = await cur.fetchone()
                    if not row:
                        return {
                            "mrr": 0.0,
                            "active_subscriptions": 0,
                            "canceled_subscriptions": 0,
                            "past_due_subscriptions": 0,
                        }
                    rd = self._row_to_dict(cur, row)
                    return {
                        "mrr": float(rd.get("mrr") or 0),
                        "active_subscriptions": int(rd.get("active_subscriptions") or 0),
                        "canceled_subscriptions": int(rd.get("canceled_subscriptions") or 0),
                        "past_due_subscriptions": int(rd.get("past_due_subscriptions") or 0),
                    }
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.get_overview failed: {exc}")
            raise

    # =========================================================================
    # Payment History
    # =========================================================================

    async def add_payment(
        self,
        *,
        org_id: int,
        stripe_invoice_id: str | None = None,
        amount_cents: int,
        currency: str = "usd",
        status: str = "succeeded",
        description: str | None = None,
        invoice_pdf_url: str | None = None,
    ) -> dict[str, Any]:
        """Record a payment in history."""
        try:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres(conn):
                    row = await conn.fetchrow(
                        """
                        INSERT INTO payment_history (org_id, stripe_invoice_id, amount_cents, currency,
                                                     status, description, invoice_pdf_url)
                        VALUES ($1, $2, $3, $4, $5, $6, $7)
                        RETURNING id, org_id, stripe_invoice_id, amount_cents, currency, status,
                                  description, invoice_pdf_url, created_at
                        """,
                        org_id, stripe_invoice_id, amount_cents, currency, status,
                        description, invoice_pdf_url,
                    )
                    return dict(row)
                else:
                    cur = await conn.execute(
                        """
                        INSERT INTO payment_history (org_id, stripe_invoice_id, amount_cents, currency,
                                                     status, description, invoice_pdf_url)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (org_id, stripe_invoice_id, amount_cents, currency, status,
                         description, invoice_pdf_url),
                    )
                    payment_id = cur.lastrowid
                    cur2 = await conn.execute(
                        "SELECT id, org_id, stripe_invoice_id, amount_cents, currency, status, "
                        "description, invoice_pdf_url, created_at FROM payment_history WHERE id = ?",
                        (payment_id,),
                    )
                    row = await cur2.fetchone()
                    return self._row_to_dict(cur2, row)
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.add_payment failed: {exc}")
            raise

    async def list_payments(
        self,
        org_id: int,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """List payment history for an organization."""
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    rows = await conn.fetch(
                        """
                        SELECT id, org_id, stripe_invoice_id, amount_cents, currency, status,
                               description, invoice_pdf_url, created_at
                        FROM payment_history
                        WHERE org_id = $1
                        ORDER BY created_at DESC
                        LIMIT $2 OFFSET $3
                        """,
                        org_id, limit, offset,
                    )
                    total = await conn.fetchval(
                        "SELECT COUNT(*) FROM payment_history WHERE org_id = $1",
                        org_id,
                    )
                    return [dict(r) for r in rows], int(total or 0)
                else:
                    cur = await conn.execute(
                        """
                        SELECT id, org_id, stripe_invoice_id, amount_cents, currency, status,
                               description, invoice_pdf_url, created_at
                        FROM payment_history
                        WHERE org_id = ?
                        ORDER BY created_at DESC
                        LIMIT ? OFFSET ?
                        """,
                        (org_id, limit, offset),
                    )
                    rows = await cur.fetchall()
                    cur2 = await conn.execute(
                        "SELECT COUNT(*) FROM payment_history WHERE org_id = ?",
                        (org_id,),
                    )
                    total_row = await cur2.fetchone()
                    payments = self._rows_to_dicts(cur, rows)
                    return payments, int(total_row[0]) if total_row else 0
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.list_payments failed: {exc}")
            raise

    # =========================================================================
    # Billing Audit Log
    # =========================================================================

    async def log_billing_action(
        self,
        *,
        org_id: int,
        action: str,
        user_id: int | None = None,
        details: dict[str, Any] | None = None,
        ip_address: str | None = None,
    ) -> dict[str, Any]:
        """Log a billing-related action for audit purposes."""
        details_json = json.dumps(details) if details else None

        try:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres(conn):
                    row = await conn.fetchrow(
                        """
                        INSERT INTO billing_audit_log (org_id, user_id, action, details, ip_address)
                        VALUES ($1, $2, $3, $4, $5)
                        RETURNING id, org_id, user_id, action, details, ip_address, created_at
                        """,
                        org_id, user_id, action, details_json, ip_address,
                    )
                    return dict(row)
                else:
                    cur = await conn.execute(
                        """
                        INSERT INTO billing_audit_log (org_id, user_id, action, details, ip_address)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (org_id, user_id, action, details_json, ip_address),
                    )
                    log_id = cur.lastrowid
                    cur2 = await conn.execute(
                        "SELECT id, org_id, user_id, action, details, ip_address, created_at "
                        "FROM billing_audit_log WHERE id = ?",
                        (log_id,),
                    )
                    row = await cur2.fetchone()
                    return self._row_to_dict(cur2, row)
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.log_billing_action failed: {exc}")
            raise

    async def list_billing_events(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Page the billing audit log (the billing events ledger).

        Args:
            limit: Page size.
            offset: Page offset.

        Returns:
            Tuple of (event dicts with org name resolved via LEFT JOIN, total rows).
        """
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    rows = await conn.fetch(
                        """
                        SELECT bal.id, bal.org_id, bal.user_id, bal.action,
                               bal.details, bal.ip_address, bal.created_at,
                               o.name as org_name
                        FROM billing_audit_log bal
                        LEFT JOIN organizations o ON bal.org_id = o.id
                        ORDER BY bal.created_at DESC, bal.id DESC
                        LIMIT $1 OFFSET $2
                        """,
                        limit, offset,
                    )
                    total = await conn.fetchval("SELECT COUNT(*) FROM billing_audit_log")
                    return [dict(r) for r in rows], int(total or 0)
                else:
                    cur = await conn.execute(
                        """
                        SELECT bal.id, bal.org_id, bal.user_id, bal.action,
                               bal.details, bal.ip_address, bal.created_at,
                               o.name as org_name
                        FROM billing_audit_log bal
                        LEFT JOIN organizations o ON bal.org_id = o.id
                        ORDER BY bal.created_at DESC, bal.id DESC
                        LIMIT ? OFFSET ?
                        """,
                        (limit, offset),
                    )
                    rows = await cur.fetchall()
                    cur2 = await conn.execute("SELECT COUNT(*) FROM billing_audit_log")
                    total_row = await cur2.fetchone()
                    return (
                        self._rows_to_dicts(cur, rows),
                        int(total_row[0]) if total_row else 0,
                    )
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.list_billing_events failed: {exc}")
            raise

    # =========================================================================
    # Stripe Webhook Events
    # =========================================================================

    async def record_webhook_event(
        self,
        stripe_event_id: str,
        event_type: str,
        event_data: dict[str, Any],
    ) -> bool:
        """
        Record a Stripe webhook event for idempotency.

        Returns True if this is a new event, False if already processed.
        """
        try:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres(conn):
                    # Try to insert, ignore conflict (idempotency)
                    row = await conn.fetchrow(
                        """
                        INSERT INTO stripe_webhook_events (stripe_event_id, event_type, event_data)
                        VALUES ($1, $2, $3)
                        ON CONFLICT (stripe_event_id) DO NOTHING
                        RETURNING id
                        """,
                        stripe_event_id, event_type, json.dumps(event_data),
                    )
                    return row is not None
                else:
                    try:
                        await conn.execute(
                            """
                            INSERT INTO stripe_webhook_events (stripe_event_id, event_type, event_data)
                            VALUES (?, ?, ?)
                            """,
                            (stripe_event_id, event_type, json.dumps(event_data)),
                        )
                        return True
                    except sqlite3.IntegrityError:
                        # Likely unique constraint violation
                        return False
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.record_webhook_event failed: {exc}")
            raise

    async def try_claim_webhook_event(
        self,
        stripe_event_id: str,
        *,
        processing_timeout_seconds: int | None = None,
    ) -> bool:
        """
        Atomically try to claim a webhook event for processing.

        Uses UPDATE ... WHERE status IN ('pending', 'failed') to ensure only one
        processor can claim the event, preventing race conditions and allowing
        manual retries of failed events. Optionally allows reclaiming stale
        events stuck in 'processing' past a timeout.

        Returns True if successfully claimed, False if already claimed/processed.
        """
        timeout_seconds: int | None = None
        if processing_timeout_seconds is not None:
            try:
                timeout_seconds = max(1, int(processing_timeout_seconds))
            except (TypeError, ValueError):
                timeout_seconds = None

        try:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres(conn):
                    if timeout_seconds is None:
                        # Atomic claim: only succeeds if status is still pending/failed.
                        result = await conn.execute(
                            """
                            UPDATE stripe_webhook_events
                            SET status = 'processing',
                                processed_at = CURRENT_TIMESTAMP,
                                error_message = NULL
                            WHERE stripe_event_id = $1 AND status IN ('pending', 'failed')
                            """,
                            stripe_event_id,
                        )
                    else:
                        # Allow stale processing claims to be reclaimed.
                        result = await conn.execute(
                            """
                            UPDATE stripe_webhook_events
                            SET status = 'processing',
                                processed_at = CURRENT_TIMESTAMP,
                                error_message = NULL
                            WHERE stripe_event_id = $1
                              AND (
                                    status IN ('pending', 'failed')
                                    OR (
                                        status = 'processing'
                                        AND COALESCE(processed_at, TIMESTAMP 'epoch')
                                            <= CURRENT_TIMESTAMP - ($2::integer * INTERVAL '1 second')
                                    )
                                  )
                            """,
                            stripe_event_id,
                            timeout_seconds,
                        )
                    # PostgreSQL returns "UPDATE N" - extract row count
                    return result and "UPDATE 1" in result
                else:
                    if timeout_seconds is None:
                        cur = await conn.execute(
                            """
                            UPDATE stripe_webhook_events
                            SET status = 'processing',
                                processed_at = CURRENT_TIMESTAMP,
                                error_message = NULL
                            WHERE stripe_event_id = ? AND status IN ('pending', 'failed')
                            """,
                            (stripe_event_id,),
                        )
                    else:
                        timeout_modifier = f"-{timeout_seconds} seconds"
                        cur = await conn.execute(
                            """
                            UPDATE stripe_webhook_events
                            SET status = 'processing',
                                processed_at = CURRENT_TIMESTAMP,
                                error_message = NULL
                            WHERE stripe_event_id = ?
                              AND (
                                    status IN ('pending', 'failed')
                                    OR (
                                        status = 'processing'
                                        AND (
                                            processed_at IS NULL
                                            OR datetime(processed_at) <= datetime('now', ?)
                                        )
                                    )
                                  )
                            """,
                            (stripe_event_id, timeout_modifier),
                        )
                    return cur.rowcount > 0
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.try_claim_webhook_event failed: {exc}")
            raise

    async def get_webhook_event_status(
        self,
        stripe_event_id: str,
    ) -> str | None:
        """Get the current status for a webhook event."""
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres(conn):
                    row = await conn.fetchrow(
                        "SELECT status FROM stripe_webhook_events WHERE stripe_event_id = $1",
                        stripe_event_id,
                    )
                    return row["status"] if row else None
                else:
                    cur = await conn.execute(
                        "SELECT status FROM stripe_webhook_events WHERE stripe_event_id = ?",
                        (stripe_event_id,),
                    )
                    row = await cur.fetchone()
                    return row[0] if row else None
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.get_webhook_event_status failed: {exc}")
            raise

    async def mark_webhook_processed(
        self,
        stripe_event_id: str,
        *,
        error_message: str | None = None,
    ) -> None:
        """Mark a webhook event as processed."""
        status = "failed" if error_message else "processed"
        try:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres(conn):
                    await conn.execute(
                        """
                        UPDATE stripe_webhook_events
                        SET status = $2,
                            processed_at = CURRENT_TIMESTAMP,
                            error_message = $3::text,
                            retry_count = CASE
                                WHEN $3::text IS NULL THEN retry_count
                                ELSE COALESCE(retry_count, 0) + 1
                            END
                        WHERE stripe_event_id = $1
                        """,
                        stripe_event_id, status, error_message,
                    )
                else:
                    await conn.execute(
                        """
                        UPDATE stripe_webhook_events
                        SET status = ?,
                            processed_at = CURRENT_TIMESTAMP,
                            error_message = ?,
                            retry_count = CASE
                                WHEN ? IS NULL THEN retry_count
                                ELSE COALESCE(retry_count, 0) + 1
                            END
                        WHERE stripe_event_id = ?
                        """,
                        (status, error_message, error_message, stripe_event_id),
                    )
        except Exception as exc:
            logger.error(f"AuthnzBillingRepo.mark_webhook_processed failed: {exc}")
            raise

    # =========================================================================
    # Effective Limits Helper
    # =========================================================================

    @staticmethod
    def _has_active_subscription(subscription: dict[str, Any] | None) -> bool:
        """Only active, trialing, and canceling subscriptions retain plan limits."""
        if not subscription:
            return False
        status = str(subscription.get("status", "")).strip().lower()
        if status not in {"active", "trialing", "canceling"}:
            return False

        # A provider update can arrive after expiry. Only local active grants
        # without a scheduled cancellation may have no end date.
        period = subscription.get("current_period_end")
        deadlines = [period] if period is not None else []
        if status == "trialing":
            deadlines.append(subscription.get("trial_end"))
        if not deadlines:
            return (
                status == "active"
                and not subscription.get("stripe_subscription_id")
                and not subscription.get("cancel_at_period_end")
            )

        now = datetime.now(timezone.utc)
        for deadline in deadlines:
            if isinstance(deadline, str):
                try:
                    if deadline.endswith("Z"):
                        deadline = deadline[:-1] + "+00:00"
                    deadline = datetime.fromisoformat(deadline)
                except ValueError:
                    return False
            if not isinstance(deadline, datetime):
                return False
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            if deadline <= now:
                return False
        return True

    def _effective_org_limits(
        self,
        subscription: dict[str, Any] | None,
        free_plan: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Merge stored overrides over canonical defaults for both read paths."""
        if subscription is not None and self._has_active_subscription(subscription):
            base_limits = get_plan_limits(subscription.get("plan_name", "free"))
            return {**base_limits, **subscription.get("effective_limits", {})}
        base_limits = get_plan_limits("free")
        free_limits = self._normalize_storage_limits((free_plan or {}).get("limits", {}) or {})
        return {**base_limits, **free_limits}

    async def get_org_limits(self, org_id: int) -> dict[str, Any]:
        """
        Get the effective limits for an organization.

        Returns merged limits from plan + custom overrides.
        Falls back to free tier if no subscription exists.
        """
        subscription = await self.get_org_subscription(org_id)
        free_plan = None
        if not self._has_active_subscription(subscription):
            free_plan = await self.get_plan_by_name("free")
        return self._effective_org_limits(subscription, free_plan)

    async def get_org_limits_on_connection(self, conn: Any, org_id: int) -> dict[str, Any]:
        """Read uncached limits only on the caller's connection; propagate failures.

        Never acquire another pool slot, start/end a transaction, or write. The
        caller owns the billing-scope transaction and its lifetime.
        """
        if conn is None:
            raise ValueError("Billing limits require a supplied connection")
        postgres = self._is_postgres(conn)
        row = await fetch_one(
            conn,
            postgres,
            """
            SELECT os.status, os.trial_end, os.current_period_end, os.stripe_subscription_id,
                   os.cancel_at_period_end, sp.name AS plan_name, sp.limits_json AS plan_limits_json,
                   os.custom_limits_json
            FROM org_subscriptions os
            JOIN subscription_plans sp ON os.plan_id = sp.id
            WHERE os.org_id = ?
            """,
            (org_id,),
            (
                "status", "trial_end", "current_period_end", "stripe_subscription_id",
                "cancel_at_period_end", "plan_name", "plan_limits_json", "custom_limits_json",
            ),
        )
        subscription = self._subscription_row_to_dict(row) if row else None
        free_plan = None
        if not self._has_active_subscription(subscription):
            row = await fetch_one(
                conn,
                postgres,
                "SELECT limits_json FROM subscription_plans WHERE name = ?",
                ("free",),
                ("limits_json",),
            )
            free_plan = self._plan_row_to_dict(row) if row else None
        return self._effective_org_limits(subscription, free_plan)

    async def get_budget_plan_contexts_on_connection(
        self, conn: Any, org_ids: list[int]
    ) -> dict[int, dict[str, Any]]:
        """Read plan labels, custom overrides and effective limits for one budget page."""
        if not org_ids:
            return {}
        postgres = self._is_postgres(conn)
        placeholders = ", ".join("?" for _ in org_ids)
        query_template = """
            SELECT os.org_id, os.status, os.trial_end, os.current_period_end, os.stripe_subscription_id,
                   os.cancel_at_period_end, sp.name AS plan_name, sp.display_name AS plan_display_name,
                   sp.limits_json AS plan_limits_json, os.custom_limits_json
            FROM org_subscriptions os JOIN subscription_plans sp ON sp.id = os.plan_id
            WHERE os.org_id IN ({placeholders})
        """
        # Format the number of placeholders. All organization IDs stay bound parameters.
        query = query_template.format(placeholders=placeholders)
        columns = (
            "org_id", "status", "trial_end", "current_period_end", "stripe_subscription_id",
            "cancel_at_period_end", "plan_name", "plan_display_name", "plan_limits_json", "custom_limits_json",
        )
        rows = await fetch_all(conn, postgres, query, org_ids, columns)
        subscriptions = {row["org_id"]: self._subscription_row_to_dict(row) for row in rows}
        free_plan = {}
        if any(not self._has_active_subscription(subscriptions.get(org_id)) for org_id in org_ids):
            row = await fetch_one(
                conn,
                postgres,
                "SELECT limits_json FROM subscription_plans WHERE name = ?",
                ("free",),
                ("limits_json",),
            )
            if row:
                free_plan = self._plan_row_to_dict(row)

        result = {}
        for org_id in org_ids:
            subscription = subscriptions.get(org_id, {})
            result[org_id] = {
                "plan_name": subscription.get("plan_name"),
                "plan_display_name": subscription.get("plan_display_name"),
                "custom_limits": subscription.get("custom_limits", {}),
                "effective_limits": self._effective_org_limits(subscription, free_plan),
            }
        return result
