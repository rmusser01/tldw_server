"""Shared linked ACP lifecycle fixtures for Chat Macros tests."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    LinkedCapacityLimits,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import (
    REQUIRED_CHECKS,
    MacroRuntimeProfile,
    build_launch_fingerprint,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import OwnerCommand
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.services.acp_linked_session_service import ACPLinkedSessionService


class FakeLinkedRuntime:
    """In-memory OwnerTransport-compatible fake supporting barriers, ordered events, and close failures."""

    def __init__(self) -> None:
        self.dispatch_count = 0
        self.commands: list[OwnerCommand] = []
        self.created_session_ids: list[str] = []
        self.closed_session_ids: list[str] = []
        self.cancelled_session_ids: list[str] = []
        self.fail_close = False
        self.fail_methods: set[str] = set()
        self.sessions: dict[str, dict[str, object]] = {}
        self.started: asyncio.Event | None = None
        self.gate: asyncio.Event | None = None
        self.next_create_response: dict[str, object] | None = None
        self.next_prompt_response: dict[str, object] | None = None
        self.next_close_response: dict[str, object] | None = None
        self.next_lookup_response: dict[str, object] | None = None

    async def request(self, command: OwnerCommand) -> dict[str, object]:
        """Handle one validated OwnerCommand without touching external runtimes."""
        if not isinstance(command, OwnerCommand):
            raise LinkedACPError("invalid_owner_command")
        self.dispatch_count += 1
        self.commands.append(command)
        if command.method in self.fail_methods:
            raise LinkedACPError("owner_command_failed")
        if command.method == "create":
            if self.next_create_response is not None:
                resp = dict(self.next_create_response)
                self.next_create_response = None
                return resp
            if command.session_id not in self.created_session_ids:
                self.created_session_ids.append(command.session_id)
            self.sessions[command.session_id] = {
                "owner_id": command.owner_id,
                "generation": command.generation,
                "epoch": command.epoch,
            }
            return {
                "session_id": command.session_id,
                "created": True,
                "owner_id": command.owner_id,
                "epoch": command.epoch,
                "cleanup_handle": f"handle-{command.session_id}",
            }
        if command.method == "prompt":
            if self.started is not None:
                self.started.set()
            if self.gate is not None:
                await self.gate.wait()
            if self.next_prompt_response is not None:
                resp = dict(self.next_prompt_response)
                self.next_prompt_response = None
                return resp
            return {
                "session_id": command.session_id,
                "status": "completed",
                "events": [{"epoch": command.epoch, "sequence": 1, "type": "text", "text": "ok"}],
                "barrier_sequence": 1,
            }
        if command.method == "cancel":
            self.cancelled_session_ids.append(command.session_id)
            return {"session_id": command.session_id, "cancelled": True}
        if command.method == "close":
            if self.fail_close:
                raise LinkedACPError("owner_command_failed")
            if self.next_close_response is not None:
                resp = dict(self.next_close_response)
                self.next_close_response = None
                return resp
            if command.session_id not in self.closed_session_ids:
                self.closed_session_ids.append(command.session_id)
            return {
                "session_id": command.session_id,
                "closed": True,
                "runtime_stopped": True,
                "resources_destroyed": True,
            }
        if command.method == "lookup":
            if self.next_lookup_response is not None:
                resp = dict(self.next_lookup_response)
                self.next_lookup_response = None
                return resp
            return {
                "session_id": command.session_id,
                "exists": command.session_id in self.sessions,
                "closed": command.session_id in self.closed_session_ids,
            }
        raise LinkedACPError("unsupported_owner_command")


@pytest.fixture()
def linked_db(tmp_path: Path) -> Iterator[ACPSessionsDB]:
    """Provide an isolated ACPSessionsDB at the current schema version."""
    db = ACPSessionsDB(db_path=str(tmp_path / "linked_acp.db"))
    try:
        yield db
    finally:
        db.close()


@pytest.fixture()
def linked_store(linked_db: ACPSessionsDB) -> ACPLinkedStore:
    """Provide an ACPLinkedStore bound to the isolated ACP database."""
    return ACPLinkedStore(linked_db)


@pytest.fixture()
def fake_runtime() -> FakeLinkedRuntime:
    """Provide a fresh fake linked runtime transport."""
    return FakeLinkedRuntime()


@pytest.fixture()
def branch_ref() -> BranchRef:
    """Provide the canonical test branch reference owned by user 7."""
    return BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")


@pytest.fixture()
def linked_capacity_limits() -> LinkedCapacityLimits:
    """Provide finite positive capacity caps for linked ACP lifecycle tests."""
    return LinkedCapacityLimits(
        owner_history_bytes=16384,
        global_history_bytes=65536,
        owner_copies=4,
        global_copies=8,
        owner_receipts=16,
        global_receipts=32,
        owner_runtime_slots=2,
        global_runtime_slots=4,
        receipt_replay_seconds=60,
    )


@pytest.fixture()
def linked_service(
    linked_store: ACPLinkedStore,
    fake_runtime: FakeLinkedRuntime,
    linked_capacity_limits: LinkedCapacityLimits,
) -> ACPLinkedSessionService:
    """Provide an ACPLinkedSessionService backed by isolated SQLite and FakeLinkedRuntime."""
    fp = build_launch_fingerprint(
        profile_key="fixture-reviewed",
        agent_version="1.0.0",
        runner_version="1.0.0",
        backend="acp_downstream",
        config_fingerprint="fixture-cfg-sha256",
    )
    profile = MacroRuntimeProfile(
        profile_key="fixture-reviewed",
        agent_version="1.0.0",
        runner_version="1.0.0",
        backend="acp_downstream",
        launch_fingerprint=fp,
        proof_ref="fixture-proof",
        verified_checks=REQUIRED_CHECKS,
    )

    async def _allow_owner(user_id: int, branch: BranchRef, session_id: str | None, action: str) -> None:
        del session_id, action
        if user_id != branch.user_id:
            raise PermissionError("forbidden")

    return ACPLinkedSessionService(
        linked_store,
        fake_runtime,
        _allow_owner,
        lambda: datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc),
        linked_capacity_limits,
        profile_provider=lambda: (profile, fp),
        max_turn_bytes=4096,
    )


@pytest.fixture()
def active_linked_session(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    branch_ref: BranchRef,
) -> dict[str, Any]:
    """Seed one active linked ACP session exclusively through DAO methods."""
    session_id = "linked-session-1"
    owner_id = "owner-1"
    epoch = 1
    receipt = linked_store.claim_operation(branch_ref, 0, 0, "seed-create-1", "create", "seed-input-v1")
    linked_store.record_runtime(receipt.receipt_id, session_id, owner_id, epoch)
    linked_store.seed_linked_session(
        session_id=session_id,
        user_id=branch_ref.user_id,
        run_id=branch_ref.run_id,
        branch_id=branch_ref.branch_id,
        generation=receipt.generation,
        root_session_id=session_id,
    )
    return {
        "session_id": session_id,
        "generation": receipt.generation,
        "receipt_id": receipt.receipt_id,
        "branch": branch_ref,
        "owner_id": owner_id,
        "epoch": epoch,
        "db": linked_db,
    }
