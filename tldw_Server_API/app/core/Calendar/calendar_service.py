"""Permission-enforcing local Calendar domain service."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from datetime import timezone as utc_timezone
from typing import TYPE_CHECKING, Any, get_args
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dateutil import parser as date_parser

from tldw_Server_API.app.core.Calendar.constants import CALENDAR_SOURCE_OWNER_PROVIDER
from tldw_Server_API.app.core.Calendar.errors import (
    CalendarItemNotFound,
    CalendarNotFound,
    CalendarPermissionDenied,
    CalendarReadOnlyError,
    CalendarValidationError,
)
from tldw_Server_API.app.core.Calendar.permissions import (
    CalendarAccessAction,
    CalendarAccessContext,
    CalendarRole,
    OrgRoleResolver,
    assert_calendar_access,
    can_manage_calendar,
)
from tldw_Server_API.app.core.DB_Management.Calendar_DB import (
    CalendarAnnotationRow,
    CalendarDatabase,
    CalendarItemRow,
    CalendarLinkRow,
    CalendarMembershipRow,
    CalendarRow,
    CalendarSyncAdmissionRow,
)

_VALID_ROLES = set(get_args(CalendarRole))
_VALID_PRINCIPAL_TYPES = {"user", "org_role"}


def _canonical_sync_window(window_start: str, window_end: str) -> tuple[str, str]:
    """Validate bounded aware ISO windows before fresh dispatch or recovery."""
    try:
        if not all(isinstance(value, str) and 1 <= len(value) <= 64 for value in (window_start, window_end)):
            raise ValueError("Invalid boundary length")
        start, end = (datetime.fromisoformat(value.replace("Z", "+00:00")) for value in (window_start, window_end))
        if start.utcoffset() is None or end.utcoffset() is None:
            raise ValueError("Sync boundaries must have offsets")
        start, end = start.astimezone(utc_timezone.utc), end.astimezone(utc_timezone.utc)
        if not timedelta(0) < end - start <= timedelta(days=7400):
            raise ValueError("Sync window is outside policy bounds")
    except (ValueError, TypeError, OverflowError) as exc:
        raise CalendarValidationError("Sync window must contain aware ISO timestamps with a positive span up to 7400 days") from exc
    return start.isoformat(), end.isoformat()

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Calendar.calendar_sync_worker import CalendarSyncJobResponse


class CalendarService:
    """Wrap Calendar DB operations with local calendar authorization rules."""

    def __init__(
        self,
        *,
        db: CalendarDatabase,
        tenant_id: str = "default",
        org_role_resolver: OrgRoleResolver | None = None,
        org_membership_resolver: Callable[[int, int], bool] | None = None,
        job_manager: Any | None = None,
    ) -> None:
        """Bind persistence to one tenant and trusted request-scoped authorization.

        Resolvers must verify the actor's active memberships; organization creation
        fails closed when no membership resolver is supplied. Jobs remains optional.
        """
        self.db = db
        self.tenant_id = tenant_id
        self.org_role_resolver = org_role_resolver
        self.org_membership_resolver = org_membership_resolver
        self.job_manager = job_manager

    def create_calendar(
        self,
        *,
        actor_user_id: int,
        name: str,
        timezone: str = "UTC",
        org_id: int | None = None,
        color: str | None = None,
        description: str | None = None,
        visibility: str = "private",
        default_reminder_policy_json: str | dict[str, Any] | None = None,
        rbac_policy_ref: str | None = None,
    ) -> CalendarRow:
        """Create a personal calendar or one in an actively verified organization.

        Organization membership must be supplied by the caller's trusted resolver;
        missing or denied membership raises CalendarPermissionDenied before writes.
        """
        if org_id is not None and (
            self.org_membership_resolver is None or not self.org_membership_resolver(actor_user_id, org_id)
        ):
            raise CalendarPermissionDenied("Calendar organization is outside the current user's active memberships")
        try:
            ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
            raise CalendarValidationError("Invalid calendar timezone") from exc
        return self.db.create_calendar(
            tenant_id=self.tenant_id,
            owner_user_id=actor_user_id,
            org_id=org_id,
            name=name,
            timezone=timezone,
            color=color,
            description=description,
            visibility=visibility,
            default_reminder_policy_json=default_reminder_policy_json,
            rbac_policy_ref=rbac_policy_ref,
        )

    def list_calendars(
        self,
        *,
        actor_user_id: int,
        include_archived: bool = False,
    ) -> list[CalendarRow]:
        calendars = self.db.list_calendars(
            tenant_id=self.tenant_id,
            include_archived=include_archived,
        )
        visible: list[CalendarRow] = []
        for calendar in calendars:
            context = self._access_context(actor_user_id, calendar)
            try:
                assert_calendar_access(context, "read")
            except CalendarPermissionDenied:
                continue
            visible.append(calendar)
        return visible

    def update_calendar(
        self,
        *,
        actor_user_id: int,
        calendar_id: int,
        **updates: Any,
    ) -> CalendarRow:
        self._assert_calendar_access(actor_user_id, calendar_id, "manage")
        return self.db.update_calendar(calendar_id, updates)

    def archive_calendar(self, *, actor_user_id: int, calendar_id: int) -> CalendarRow:
        self._assert_calendar_access(actor_user_id, calendar_id, "manage")
        return self.db.archive_calendar(calendar_id)

    def add_membership(
        self,
        *,
        actor_user_id: int,
        calendar_id: int,
        principal_type: str,
        principal_id: str | int,
        role: CalendarRole,
    ) -> CalendarMembershipRow:
        self._assert_calendar_access(actor_user_id, calendar_id, "manage")
        self._validate_membership(principal_type=principal_type, role=role)
        return self.db.create_membership(
            calendar_id=calendar_id,
            principal_type=principal_type,
            principal_id=principal_id,
            role=role,
        )

    def list_memberships(
        self,
        *,
        actor_user_id: int,
        calendar_id: int,
    ) -> list[CalendarMembershipRow]:
        self._assert_calendar_access(actor_user_id, calendar_id, "manage")
        return self.db.list_memberships(calendar_id)

    def remove_membership(
        self,
        *,
        actor_user_id: int,
        calendar_id: int,
        principal_type: str,
        principal_id: str | int,
    ) -> int:
        self._assert_calendar_access(actor_user_id, calendar_id, "manage")
        if principal_type not in _VALID_PRINCIPAL_TYPES:
            raise CalendarValidationError(f"Unsupported calendar principal type: {principal_type}")
        return self.db.remove_membership(
            calendar_id=calendar_id,
            principal_type=principal_type,
            principal_id=principal_id,
        )

    def create_item(
        self,
        *,
        actor_user_id: int,
        calendar_id: int,
        kind: str,
        title: str,
        description: str | None = None,
        location: str | None = None,
        start_at: str | None = None,
        end_at: str | None = None,
        due_at: str | None = None,
        timezone: str | None = None,
        all_day: bool = False,
        status: str = "confirmed",
        local_tags_json: str | list[str] | None = None,
        metadata_json: str | dict[str, Any] | None = None,
    ) -> CalendarItemRow:
        context = self._assert_calendar_access(actor_user_id, calendar_id, "write")
        timezone = timezone or context.calendar.timezone
        self._validate_item_time(kind=kind, start_at=start_at, due_at=due_at, end_at=end_at, timezone_name=timezone)
        return self.db.create_item(
            calendar_id=calendar_id,
            kind=kind,
            title=title,
            description=description,
            location=location,
            start_at=start_at,
            end_at=end_at,
            due_at=due_at,
            timezone=timezone,
            all_day=all_day,
            status=status,
            local_tags_json=local_tags_json,
            metadata_json=metadata_json,
        )

    def get_item(self, *, actor_user_id: int, item_id: int) -> CalendarItemRow:
        item, _ = self._item_and_context(actor_user_id, item_id)
        return item

    def update_item(
        self,
        *,
        actor_user_id: int,
        item_id: int,
        **updates: Any,
    ) -> CalendarItemRow:
        item, _ = self._item_and_context(actor_user_id, item_id)
        self._raise_if_provider_owned(item)
        self._assert_calendar_access(actor_user_id, item.calendar_id, "write")
        if {"kind", "start_at", "end_at", "due_at", "timezone", "all_day"} & updates.keys():
            try:
                zone = ZoneInfo(updates.get("timezone", item.timezone) or "UTC")
                for name in ("start_at", "end_at", "due_at"):
                    value, original = updates.get(name), getattr(item, name)
                    if not value or not original or "T" not in value:
                        continue
                    moment = date_parser.isoparse(value)
                    if moment.tzinfo is not None:
                        continue
                    previous = date_parser.isoparse(original)
                    # Retain repeated-hour lineage without freezing the offset on later DST dates.
                    fold = previous.astimezone(zone).fold if previous.tzinfo is not None else 0
                    updates[name] = moment.replace(tzinfo=zone, fold=fold).isoformat()
            except (TypeError, ValueError, ZoneInfoNotFoundError) as exc:
                raise CalendarValidationError("Calendar times must use valid ISO timestamps and an IANA timezone") from exc
            self._validate_item_time(
                kind=str(updates.get("kind", item.kind)),
                start_at=updates.get("start_at", item.start_at),
                due_at=updates.get("due_at", item.due_at),
                end_at=updates.get("end_at", item.end_at),
                timezone_name=updates.get("timezone", item.timezone),
            )
        return self.db.update_item(item_id, updates)

    def delete_item(self, *, actor_user_id: int, item_id: int) -> CalendarItemRow:
        item, _ = self._item_and_context(actor_user_id, item_id)
        self._raise_if_provider_owned(item)
        self._assert_calendar_access(actor_user_id, item.calendar_id, "write")
        return self.db.soft_delete_item(item_id)

    def list_items_window(
        self,
        *,
        actor_user_id: int,
        calendar_ids: list[int],
        window_start: str,
        window_end: str,
    ) -> list[CalendarItemRow]:
        readable_calendar_ids = [
            calendar_id for calendar_id in calendar_ids if self._can_read_calendar(actor_user_id, calendar_id)
        ]
        items = self.db.list_items_window(
            calendar_ids=readable_calendar_ids,
            window_start=window_start,
            window_end=window_end,
        )
        return self.filter_readable_items(actor_user_id=actor_user_id, items=items)

    def filter_readable_items(
        self, *, actor_user_id: int, items: list[CalendarItemRow],
    ) -> list[CalendarItemRow]:
        """Authorize loaded rows with per-calendar contexts and batch provider ownership.

        Missing, foreign-tenant, or unreadable calendars and private provider imports
        are omitted. No item rows are re-fetched, and caches live only for this call.
        """
        contexts: dict[int, CalendarAccessContext] = {}
        for calendar_id in {item.calendar_id for item in items}:
            try:
                contexts[calendar_id] = self._assert_calendar_access(actor_user_id, calendar_id, "read")
            except (CalendarNotFound, CalendarPermissionDenied):
                continue
        binding_ids = {
            item.external_binding_id for item in items
            if (context := contexts.get(item.calendar_id)) is not None
            and actor_user_id != context.calendar.owner_user_id
            and (item.provider_owned or item.source_owner == CALENDAR_SOURCE_OWNER_PROVIDER)
            and item.external_binding_id is not None
        }
        owners = self.db.list_provider_binding_owners(binding_ids, tenant_id=self.tenant_id)
        return [
            item for item in items
            if (context := contexts.get(item.calendar_id)) is not None
            and (
                not (item.provider_owned or item.source_owner == CALENDAR_SOURCE_OWNER_PROVIDER)
                or actor_user_id == context.calendar.owner_user_id
                or (item.external_binding_id is not None and owners.get(item.external_binding_id) == actor_user_id)
            )
        ]

    def create_annotation(
        self,
        *,
        actor_user_id: int,
        item_id: int,
        body: str,
        tags: list[str] | None = None,
    ) -> CalendarAnnotationRow:
        item, _ = self._item_and_context(actor_user_id, item_id)
        self._assert_calendar_access(actor_user_id, item.calendar_id, "comment")
        return self.db.create_annotation(
            calendar_item_id=item_id,
            author_user_id=actor_user_id,
            body=body,
            tags_json=tags,
        )

    def update_annotation(
        self,
        *,
        actor_user_id: int,
        annotation_id: int,
        body: str | None = None,
        tags: list[str] | None = None,
    ) -> CalendarAnnotationRow:
        annotation = self.db.get_annotation(annotation_id)
        item, context = self._item_and_context(actor_user_id, annotation.calendar_item_id)
        self._assert_calendar_access(actor_user_id, item.calendar_id, "comment")
        if annotation.author_user_id != actor_user_id and not can_manage_calendar(context):
            raise CalendarPermissionDenied("Only annotation authors or calendar owners can edit annotations")
        patch: dict[str, Any] = {}
        if body is not None:
            patch["body"] = body
        if tags is not None:
            patch["tags_json"] = tags
        return self.db.update_annotation(annotation_id, patch)

    def delete_annotation(self, *, actor_user_id: int, annotation_id: int) -> int:
        annotation = self.db.get_annotation(annotation_id)
        item, context = self._item_and_context(actor_user_id, annotation.calendar_item_id)
        self._assert_calendar_access(actor_user_id, item.calendar_id, "comment")
        if annotation.author_user_id != actor_user_id and not can_manage_calendar(context):
            raise CalendarPermissionDenied("Only annotation authors or calendar owners can delete annotations")
        return self.db.delete_annotation(annotation_id)

    def list_annotations(
        self,
        *,
        actor_user_id: int,
        item_id: int,
    ) -> list[CalendarAnnotationRow]:
        self._item_and_context(actor_user_id, item_id)
        return self.db.list_annotations(item_id)

    def update_local_tags(
        self,
        *,
        actor_user_id: int,
        item_id: int,
        tags: list[str],
    ) -> CalendarAnnotationRow:
        item, _ = self._item_and_context(actor_user_id, item_id)
        self._assert_calendar_access(actor_user_id, item.calendar_id, "comment")
        for annotation in self.db.list_annotations(item_id):
            if annotation.author_user_id == actor_user_id and annotation.body == "":
                return self.db.update_annotation(annotation.id, tags_json=tags)
        return self.db.create_annotation(
            calendar_item_id=item_id,
            author_user_id=actor_user_id,
            body="",
            tags_json=tags,
        )

    def create_link(
        self,
        *,
        actor_user_id: int,
        item_id: int,
        target_type: str,
        target_id: str | int,
        label: str | None = None,
        url: str | None = None,
        metadata_json: str | dict[str, Any] | None = None,
    ) -> CalendarLinkRow:
        item, _ = self._item_and_context(actor_user_id, item_id)
        self._assert_calendar_access(actor_user_id, item.calendar_id, "write")
        return self.db.create_link(
            calendar_item_id=item_id,
            target_type=target_type,
            target_id=target_id,
            label=label,
            url=url,
            metadata_json=metadata_json,
        )

    def list_links(self, *, actor_user_id: int, item_id: int) -> list[CalendarLinkRow]:
        self._item_and_context(actor_user_id, item_id)
        return self.db.list_links(item_id)

    def delete_link(self, *, actor_user_id: int, link_id: int, item_id: int | None = None) -> int:
        link = self.db.get_link(link_id)
        if item_id is not None and link.calendar_item_id != item_id:
            raise CalendarItemNotFound("Calendar link does not belong to this item")
        item, _ = self._item_and_context(actor_user_id, link.calendar_item_id)
        self._assert_calendar_access(actor_user_id, item.calendar_id, "write")
        return self.db.delete_link(link_id)

    def copy_provider_item(
        self,
        *,
        actor_user_id: int,
        item_id: int,
        target_calendar_id: int | None = None,
        title: str | None = None,
    ) -> CalendarItemRow:
        source, _ = self._item_and_context(actor_user_id, item_id)
        if not source.provider_owned or source.source_owner != CALENDAR_SOURCE_OWNER_PROVIDER:
            raise CalendarValidationError("Only provider-owned calendar items can be copied")
        destination_calendar_id = target_calendar_id or source.calendar_id
        self._assert_calendar_access(actor_user_id, destination_calendar_id, "write")
        return self.db.create_item(
            calendar_id=destination_calendar_id,
            kind=source.kind,
            title=title or source.title,
            description=source.description,
            location=source.location,
            start_at=source.start_at,
            end_at=source.end_at,
            due_at=source.due_at,
            timezone=source.timezone,
            all_day=source.all_day,
            status=source.status,
            local_tags_json=source.local_tags_json,
            metadata_json=source.metadata_json,
            copied_from_item_id=source.id,
        )

    def trigger_binding_sync(
        self, *, actor_user_id: int, binding_id: int, window_start: str | None = None,
        window_end: str | None = None, reason: str = "manual",
    ) -> CalendarSyncJobResponse:
        """Own manual sync authorization, configured defaults, and typed admission."""
        from tldw_Server_API.app.core.Calendar.calendar_sync_worker import _assert_account_scope

        binding = self.db.get_external_binding(binding_id)
        account = self.db.get_external_account(binding.account_id)
        _assert_account_scope(account, actor_user_id=actor_user_id, tenant_id=self.tenant_id)
        now = datetime.now(utc_timezone.utc)
        return self.queue_binding_sync(
            actor_user_id=actor_user_id, binding_id=binding_id, reason=reason,
            window_start=window_start or (now - timedelta(days=binding.lookback_days)).isoformat(),
            window_end=window_end or (now + timedelta(days=binding.lookahead_days)).isoformat(),
        )

    def queue_binding_sync(
        self,
        *,
        actor_user_id: int,
        binding_id: int,
        reason: str,
        window_start: str,
        window_end: str,
    ) -> CalendarSyncJobResponse:
        """Queue an authorized sync with aware ISO boundaries normalized to UTC.

        Raises CalendarValidationError before queue or audit writes for malformed,
        naive, nonpositive, or over-7400-day windows (the combined policy maximum).
        """
        if self.job_manager is None:
            raise CalendarValidationError("Calendar sync job manager is not configured")
        window_start, window_end = _canonical_sync_window(window_start, window_end)
        from tldw_Server_API.app.core.Calendar.calendar_sync_worker import queue_calendar_binding_sync

        return queue_calendar_binding_sync(
            db=self.db,
            job_manager=self.job_manager,
            actor_user_id=actor_user_id,
            tenant_id=self.tenant_id,
            binding_id=binding_id,
            reason=reason,
            window_start=window_start,
            window_end=window_end,
        )

    def recover_sync_admission(self, admission: CalendarSyncAdmissionRow) -> CalendarSyncJobResponse | None:
        """Recover one validated scoped intent without admitting successor work."""
        if self.job_manager is None:
            raise CalendarValidationError("Calendar sync job manager is not configured")
        if admission.tenant_id != self.tenant_id:
            raise CalendarPermissionDenied("Calendar sync admission is outside the current tenant scope")
        payload = json.loads(admission.payload_json)
        _canonical_sync_window(payload["window_start"], payload["window_end"])
        from tldw_Server_API.app.core.Calendar.calendar_sync_worker import recover_calendar_sync_admission

        return recover_calendar_sync_admission(db=self.db, job_manager=self.job_manager, admission=admission)

    def _can_read_calendar(self, actor_user_id: int, calendar_id: int) -> bool:
        try:
            self._assert_calendar_access(actor_user_id, calendar_id, "read")
        except CalendarPermissionDenied:
            return False
        return True

    def _can_read_item(self, *, actor_user_id: int, item: CalendarItemRow) -> bool:
        try:
            context = self._assert_calendar_access(actor_user_id, item.calendar_id, "read")
            self._assert_provider_item_visible(actor_user_id, item, context)
        except CalendarPermissionDenied:
            return False
        return True

    def _assert_calendar_access(
        self,
        actor_user_id: int,
        calendar_id: int,
        action: CalendarAccessAction,
    ) -> CalendarAccessContext:
        calendar = self.db.get_calendar(calendar_id, include_archived=action == "manage")
        if calendar.tenant_id != self.tenant_id:
            raise CalendarPermissionDenied("Calendar is outside the service tenant")
        context = self._access_context(actor_user_id, calendar)
        assert_calendar_access(context, action)
        return context

    def _item_and_context(
        self,
        actor_user_id: int,
        item_id: int,
    ) -> tuple[CalendarItemRow, CalendarAccessContext]:
        item = self.db.get_item(item_id)
        context = self._assert_calendar_access(actor_user_id, item.calendar_id, "read")
        self._assert_provider_item_visible(actor_user_id, item, context)
        return item, context

    def _access_context(
        self,
        actor_user_id: int,
        calendar: CalendarRow,
    ) -> CalendarAccessContext:
        return CalendarAccessContext(
            actor_user_id=actor_user_id,
            calendar=calendar,
            memberships=self.db.list_memberships(calendar.id),
            org_role_resolver=self.org_role_resolver,
        )

    @staticmethod
    def _raise_if_provider_owned(item: CalendarItemRow) -> None:
        if item.provider_owned or item.source_owner == CALENDAR_SOURCE_OWNER_PROVIDER:
            raise CalendarReadOnlyError("Provider-owned items are read-only")

    def _assert_provider_item_visible(
        self,
        actor_user_id: int,
        item: CalendarItemRow,
        context: CalendarAccessContext,
    ) -> None:
        if not item.provider_owned and item.source_owner != CALENDAR_SOURCE_OWNER_PROVIDER:
            return
        if actor_user_id == context.calendar.owner_user_id:
            return
        if item.external_binding_id is not None:
            binding = self.db.get_external_binding(item.external_binding_id, include_deleted=True)
            account = self.db.get_external_account(binding.account_id, include_deleted=True)
            if actor_user_id == account.user_id:
                return
        raise CalendarPermissionDenied("Provider-owned personal calendar imports are private")

    @staticmethod
    def _validate_membership(*, principal_type: str, role: str) -> None:
        if principal_type not in _VALID_PRINCIPAL_TYPES:
            raise CalendarValidationError(f"Unsupported calendar principal type: {principal_type}")
        if role not in _VALID_ROLES:
            raise CalendarValidationError(f"Unsupported calendar role: {role}")

    @staticmethod
    def _validate_item_time(
        *,
        kind: str,
        start_at: str | None,
        due_at: str | None,
        end_at: str | None = None,
        timezone_name: str | None = None,
    ) -> None:
        if kind == "event" and not start_at:
            raise CalendarValidationError("Calendar events require start_at")
        if kind == "todo" and not (start_at or due_at):
            raise CalendarValidationError("Calendar todos require due_at or start_at")
        if kind not in {"event", "todo"}:
            raise CalendarValidationError(f"Unsupported calendar item kind: {kind}")
        try:
            zone = ZoneInfo(timezone_name) if timezone_name else utc_timezone.utc
            parsed = {}
            for name, value in {"start_at": start_at, "end_at": end_at, "due_at": due_at}.items():
                if value is None:
                    continue
                moment = date_parser.isoparse(value)
                parsed[name] = moment if moment.tzinfo else moment.replace(tzinfo=zone)
        except (TypeError, ValueError, ZoneInfoNotFoundError) as exc:
            raise CalendarValidationError(
                "Calendar times must be valid ISO dates/timestamps and use an IANA timezone"
            ) from exc
        if "end_at" in parsed:
            anchor = parsed.get("start_at") or parsed.get("due_at")
            if anchor is None or parsed["end_at"] < anchor:
                raise CalendarValidationError("Calendar end_at must not precede start_at/due_at")


__all__ = ["CalendarService"]
