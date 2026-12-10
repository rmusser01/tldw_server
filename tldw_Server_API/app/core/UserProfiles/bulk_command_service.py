"""
Bulk UserProfiles command helpers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from .service import UserProfileService
from .update_service import AppliedProfileEntry


@dataclass(repr=False)
class BulkProfileSnapshot:
    """Direct and inherited values for replaying one user's accepted entries in request order."""

    direct: dict[str, Any] = field(default_factory=dict)
    defaults: dict[str, Any] = field(default_factory=dict)
    org_rows: list[dict[str, Any]] = field(default_factory=list)
    team_rows: list[dict[str, Any]] = field(default_factory=list)
    active_team_ids: set[int] = field(default_factory=set)
    eligible_team_ids: set[int] = field(default_factory=set)
    _inherited: dict[str, tuple[Any, str]] | None = field(default=None, init=False)

    def apply_team_entry(self, entry: AppliedProfileEntry) -> None:
        """Advance active override sources when an accepted entry changes membership."""
        team_id = entry.value["team_id"]
        if entry.value["action"] == "remove":
            self.active_team_ids.discard(team_id)
        elif not entry.membership_before["member"] and team_id in self.eligible_team_ids:
            self.active_team_ids.add(team_id)
        self._inherited = None

    def value(self, key: str) -> Any:
        """Return the effective value at this point in the submitted batch."""
        if key in self.direct:
            return self.direct[key]
        if self._inherited is None:
            teams = [row for row in self.team_rows if row["team_id"] in self.active_team_ids]
            self._inherited = UserProfileService.resolve_group_config(self.org_rows, teams)
        group = self._inherited.get(key)
        return group[0] if group is not None else self.defaults.get(key)


class ProfileBulkCommandService:
    """Pure helper surface for bulk profile command orchestration."""

    @staticmethod
    def filter_visible_targets(
        *,
        candidate_user_ids: Iterable[int | str],
        visible_user_ids: Iterable[int | str],
    ) -> list[int]:
        visible = {int(user_id) for user_id in visible_user_ids}
        filtered: list[int] = []
        seen: set[int] = set()
        for user_id in candidate_user_ids:
            coerced = int(user_id)
            if coerced not in visible or coerced in seen:
                continue
            filtered.append(coerced)
            seen.add(coerced)
        return filtered

    @staticmethod
    def requires_confirmation(
        *,
        dry_run: bool,
        total_targets: int,
        threshold: int,
        confirmed: bool,
    ) -> bool:
        return not dry_run and total_targets > threshold and not confirmed

    @staticmethod
    def build_diffs(
        *,
        entries: Iterable[AppliedProfileEntry],
        snapshot: BulkProfileSnapshot,
        mask_value: Callable[[str, Any], Any],
    ) -> list[dict[str, Any]]:
        diffs = []
        for entry in entries:
            key, value = entry.key, entry.value
            if key.startswith("memberships."):
                before = entry.membership_before
                if key == "memberships.teams.member":
                    snapshot.apply_team_entry(entry)
            else:
                before = snapshot.value(key)
                if value is None:
                    snapshot.direct.pop(key, None)
                    value = snapshot.value(key)
                else:
                    snapshot.direct[key] = value
            diffs.append({"key": key, "before": mask_value(key, before), "after": mask_value(key, value)})
        return diffs
