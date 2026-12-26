"""Package-local profile store primitives for MCP Unified."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from threading import Lock
from typing import Any

from mcp_unified.interfaces.storage import GatewayPatchConflictError
from mcp_unified.storage.models import ProfileAssignment

from .defaults import is_gateway_default, select_gateway_default_assignment
from .models import MCPProfile


class ProfileStoreUnavailableError(RuntimeError):
    """Raised when a profile store cannot serve requests."""


class ProfileAlreadyExistsError(RuntimeError):
    """Raised when an atomic profile create conflicts with an existing id."""

    def __init__(self, profile_id: str) -> None:
        super().__init__(f"Profile already exists: {profile_id}")
        self.profile_id = profile_id


class ProfileAssignmentStoreUnavailableError(RuntimeError):
    """Raised when a profile-assignment store cannot serve requests."""


class InMemoryProfileStore:
    """In-memory profile store for tests and standalone bootstrap."""

    def __init__(
        self,
        profiles: Iterable[MCPProfile | Mapping[str, Any]] | None = None,
    ) -> None:
        self._lock = Lock()
        self._profiles: dict[str, MCPProfile] = {}
        for profile in profiles or ():
            validated = self._validate_profile(profile)
            self._profiles[validated.id] = validated

    async def get_profile(self, profile_id: str) -> MCPProfile | None:
        """Return a copy of a stored profile by id, or None when absent."""
        with self._lock:
            profile = self._profiles.get(profile_id)
        if profile is None:
            return None
        return profile.model_copy(deep=True)

    async def list_profiles(self) -> list[MCPProfile]:
        """Return copy-isolated profiles sorted by id for deterministic callers."""
        with self._lock:
            profiles = self._profiles.copy()
        return [profiles[profile_id].model_copy(deep=True) for profile_id in sorted(profiles)]

    async def upsert_profile(
        self,
        profile: MCPProfile | Mapping[str, Any],
        *,
        expected: MCPProfile | None = None,
    ) -> MCPProfile:
        """Store a profile document and return a copy-isolated stored value."""
        validated = self._validate_profile(profile)
        # Stored instances are never mutated or exposed to callers. Compare
        # JSON outside the lock, then check identity before the atomic swap.
        if expected is not None:
            with self._lock:
                current = self._profiles.get(validated.id)
            if current is None or current.model_dump_json() != expected.model_dump_json():
                raise GatewayPatchConflictError(validated.id)
        with self._lock:
            if expected is not None and self._profiles.get(validated.id) is not current:
                raise GatewayPatchConflictError(validated.id)
            self._profiles[validated.id] = validated
        return validated.model_copy(deep=True)

    async def create_profile(
        self,
        profile: MCPProfile | Mapping[str, Any],
    ) -> MCPProfile:
        """Create a profile only when its id is absent."""
        validated = self._validate_profile(profile)
        with self._lock:
            if validated.id in self._profiles:
                raise ProfileAlreadyExistsError(validated.id)
            self._profiles[validated.id] = validated
        return validated.model_copy(deep=True)

    async def delete_profile(self, profile_id: str) -> bool:
        """Delete a profile by id and return whether it existed."""
        with self._lock:
            return self._profiles.pop(profile_id, None) is not None

    @staticmethod
    def _validate_profile(profile: MCPProfile | Mapping[str, Any]) -> MCPProfile:
        """Validate and deep-copy a profile-like object for storage."""
        if isinstance(profile, MCPProfile):
            return profile.model_copy(deep=True)
        return MCPProfile.model_validate(profile)


class InMemoryProfileAssignmentStore:
    """In-memory profile assignment store for tests and standalone bootstrap."""

    def __init__(
        self,
        assignments: Iterable[ProfileAssignment | Mapping[str, Any]] | None = None,
    ) -> None:
        self._lock = Lock()
        self._assignments: dict[str, ProfileAssignment] = {}
        for assignment in assignments or ():
            validated = self._validate_assignment(assignment)
            self._assignments[validated.id] = validated
        self._gateway_defaults = {key: row for key, row in self._assignments.items() if is_gateway_default(row)}
        self._gateway_default = select_gateway_default_assignment(self._gateway_defaults.values())

    async def get_gateway_default_assignment(self) -> ProfileAssignment | None:
        """Return a caller-owned copy of the current global default."""
        with self._lock:
            current = self._gateway_default
        if current is None:
            return None
        assignment: ProfileAssignment = current.model_copy(deep=True)
        return assignment

    async def get_assignment(self, assignment_id: str) -> ProfileAssignment | None:
        """Return a copy of a stored assignment by id, or None when absent."""
        with self._lock:
            assignment = self._assignments.get(assignment_id)
        if assignment is None:
            return None
        return assignment.model_copy(deep=True)

    async def list_assignments(
        self,
        *,
        profile_id: str | None = None,
        principal_id: str | None = None,
        workspace_id: str | None = None,
    ) -> list[ProfileAssignment]:
        """Return copy-isolated assignments matching optional filters."""
        with self._lock:
            assignments = [
                assignment
                for assignment in self._assignments.values()
                if (profile_id is None or assignment.profile_id == profile_id)
                and (principal_id is None or assignment.principal_id == principal_id)
                and (workspace_id is None or assignment.workspace_id == workspace_id)
            ]
        return [assignment.model_copy(deep=True) for assignment in sorted(assignments, key=lambda item: item.id)]

    async def upsert_assignment(
        self,
        assignment: ProfileAssignment | Mapping[str, Any],
    ) -> ProfileAssignment:
        """Store an assignment document and return a copy-isolated value."""
        validated = self._validate_assignment(assignment)
        with self._lock:
            self._assignments[validated.id] = validated
            self._update_gateway_default(validated.id, validated)
        return validated.model_copy(deep=True)

    async def delete_assignment(self, assignment_id: str) -> bool:
        """Delete an assignment by id and return whether it existed."""
        with self._lock:
            self._update_gateway_default(assignment_id, None)
            return self._assignments.pop(assignment_id, None) is not None

    def _update_gateway_default(self, assignment_id: str, assignment: ProfileAssignment | None) -> None:
        """Reconsider only global candidates when a write changes that set."""
        if assignment is not None and is_gateway_default(assignment):
            self._gateway_defaults[assignment_id] = assignment
        elif self._gateway_defaults.pop(assignment_id, None) is None:
            return
        self._gateway_default = select_gateway_default_assignment(self._gateway_defaults.values())

    @staticmethod
    def _validate_assignment(
        assignment: ProfileAssignment | Mapping[str, Any],
    ) -> ProfileAssignment:
        """Validate and deep-copy an assignment-like object for storage."""
        if isinstance(assignment, ProfileAssignment):
            return assignment.model_copy(deep=True)
        return ProfileAssignment.model_validate(assignment)
