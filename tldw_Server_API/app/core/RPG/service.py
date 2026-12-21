from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from tldw_Server_API.app.core.DB_Management.RPG_DB import (
    CampaignUpdateResult,
    RPGRepository,
    SessionUpdateResult,
    SnapshotRebuildResult,
)
from tldw_Server_API.app.core.RPG import adventure
from tldw_Server_API.app.core.RPG.authority import decide_authority
from tldw_Server_API.app.core.RPG.combat import CombatAction, resolve_action
from tldw_Server_API.app.core.RPG.constants import MAX_RPG_CONTEXT_CHARS
from tldw_Server_API.app.core.RPG.context import SessionContext, SessionContextBuilder
from tldw_Server_API.app.core.RPG.custom_rules import custom_check, definition
from tldw_Server_API.app.core.RPG.dice import DiceRoller
from tldw_Server_API.app.core.RPG.equipment import equipped_bonus
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGValidationError
from tldw_Server_API.app.core.RPG.events import (
    SUPPORTED_EVENT_TYPES,
    canonical_request_hash,
    journal_payload,
    validate_event_envelope,
)
from tldw_Server_API.app.core.RPG.generation import GenerationConfig, GenerationRequest
from tldw_Server_API.app.core.RPG.mechanics import CheckRequest, RollRequest, resolve_command
from tldw_Server_API.app.core.RPG.models import (
    RPGCampaign,
    RPGSession,
    RPGSessionEvent,
    RPGSnapshotState,
)
from tldw_Server_API.app.core.RPG.proposals import RPGProposalRecord
from tldw_Server_API.app.core.RPG.recaps import summarize, validate_recap
from tldw_Server_API.app.core.RPG.reducer import reduce_events
from tldw_Server_API.app.core.RPG.rules.adapters import RuleAdapterRegistry, build_default_adapter_registry
from tldw_Server_API.app.core.RPG.rules.answering import RulesAnswerOptions
from tldw_Server_API.app.core.RPG.rules.content_packs import RuleLookupResult
from tldw_Server_API.app.core.RPG.rules.lookup import RulesLookupService
from tldw_Server_API.app.core.RPG.rules.refs import (
    RulesPackRef,
    RulesPackRefReplacementResult,
    RulesPackSourceValidator,
    normalize_rules_pack_ref_payloads,
    rules_pack_ref_from_dict,
    rules_pack_ref_to_dict,
)
from tldw_Server_API.app.core.RPG.sheets import validate_actor_sheet


@dataclass(frozen=True, slots=True)
class RPGServiceProposal:
    id: int
    session_id: int
    status: str
    proposed_events: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class RecordEventsResult:
    committed_events: list[RPGSessionEvent]
    proposal: RPGServiceProposal | None


@dataclass(frozen=True, slots=True)
class SnapshotResult:
    snapshot_version: int
    last_event_sequence: int
    snapshot: RPGSnapshotState
    diagnostics: dict[str, Any]


class RPGService:
    def __init__(
        self,
        repo: RPGRepository,
        owner_user_id: int,
        adapter_registry: RuleAdapterRegistry | None = None,
        rules_source_validator: RulesPackSourceValidator | None = None,
        rules_lookup_service: RulesLookupService | None = None,
    ) -> None:
        self.repo = repo
        self.owner_user_id = owner_user_id
        self.adapter_registry = adapter_registry or build_default_adapter_registry()
        self.rules_source_validator = rules_source_validator
        self.rules_lookup_service = rules_lookup_service or RulesLookupService()

    def create_campaign(
        self,
        title: str,
        description: str | None,
        default_adapter_key: str,
        idempotency_key: str,
    ) -> RPGCampaign:
        self._require_idempotency_key(idempotency_key)
        adapter = self.adapter_registry.get(default_adapter_key)
        request_hash = canonical_request_hash(
            {
                "title": title,
                "description": description,
                "default_adapter_key": adapter.adapter_key,
                "default_adapter_version": adapter.adapter_version,
            }
        )
        return self.repo.create_campaign(
            owner_user_id=self.owner_user_id,
            title=title,
            description=description,
            default_adapter_key=adapter.adapter_key,
            default_adapter_version=adapter.adapter_version,
            settings={},
            linked_rules_pack_refs=[],
            idempotency_key=idempotency_key,
            request_payload_hash=request_hash,
            source_type="user",
        )

    def create_session(
        self,
        campaign_id: int,
        title: str,
        adapter_key: str,
        idempotency_key: str,
        active_rules_pack_refs: list[dict[str, Any]] | None = None,
        *,
        continue_from: tuple[int, int] | None = None,
        branch_from: tuple[int, int] | None = None,
    ) -> RPGSession:
        """Start fresh, continue at the head or branch at an immutable checkpoint."""
        if continue_from is not None and branch_from is not None:
            raise RPGValidationError("choose_one_checkpoint")
        self._require_idempotency_key(idempotency_key)
        adapter = self.adapter_registry.get(adapter_key)
        authority_settings = {"model_auto_commit": False, "mcp_auto_commit": False}
        campaign = self.repo.get_campaign(owner_user_id=self.owner_user_id, campaign_id=campaign_id)
        active_refs = self._prepare_session_rules_pack_refs(active_rules_pack_refs, campaign)
        active_refs_request = self._session_rules_pack_refs_request(active_rules_pack_refs, active_refs)
        request_hash = canonical_request_hash(
            {
                "campaign_id": campaign_id,
                "title": title,
                "adapter_key": adapter.adapter_key,
                "adapter_version": adapter.adapter_version,
                "authority_settings": authority_settings,
                "active_rules_pack_refs": active_refs_request,
                # Preserve hashes for requests made before continuation existed.
                **({"branch_from": branch_from} if branch_from is not None else {}),
                **({"continue_from": continue_from} if continue_from is not None else {}),
            }
        )
        replay = self.repo.replay_create_session(
            owner_user_id=self.owner_user_id,
            campaign_id=campaign_id,
            idempotency_key=idempotency_key,
            request_payload_hash=request_hash,
            source_type="user",
        )
        if replay is not None:
            return replay
        self._validate_explicit_session_rules_pack_refs(active_rules_pack_refs, active_refs)
        return self.repo.create_session(
            owner_user_id=self.owner_user_id,
            campaign_id=campaign_id,
            title=title,
            adapter_key=adapter.adapter_key,
            adapter_version=adapter.adapter_version,
            authority_settings=authority_settings,
            linked_chat_id=None,
            continue_from=continue_from,
            branch_from=branch_from,
            active_rules_pack_refs=active_refs,
            idempotency_key=idempotency_key,
            request_payload_hash=request_hash,
            source_type="user",
        )

    def list_campaign_rules_pack_refs(self, campaign_id: int) -> RulesPackRefReplacementResult:
        campaign = self.repo.get_campaign(owner_user_id=self.owner_user_id, campaign_id=campaign_id)
        return RulesPackRefReplacementResult(
            refs=[rules_pack_ref_from_dict(ref) for ref in campaign.linked_rules_pack_refs],
            version=campaign.version,
        )

    def list_session_rules_pack_refs(self, session_id: int) -> RulesPackRefReplacementResult:
        session = self.repo.get_session(owner_user_id=self.owner_user_id, session_id=session_id)
        return RulesPackRefReplacementResult(
            refs=[rules_pack_ref_from_dict(ref) for ref in session.active_rules_pack_refs],
            version=session.version,
        )

    async def replace_campaign_rules_pack_refs(
        self,
        campaign_id: int,
        refs: list[dict[str, Any]],
        expected_version: int,
        idempotency_key: str,
        source_type: str = "user",
    ) -> RulesPackRefReplacementResult:
        self._require_idempotency_key(idempotency_key)
        campaign = self.repo.get_campaign(owner_user_id=self.owner_user_id, campaign_id=campaign_id)
        normalized = self._normalize_rules_pack_refs(refs, campaign.linked_rules_pack_refs)
        normalized_dicts = [rules_pack_ref_to_dict(ref) for ref in normalized]
        request_hash = canonical_request_hash(
            {
                "target_type": "campaign",
                "campaign_id": campaign_id,
                "rules_pack_refs": self._rules_pack_ref_request_dicts(normalized),
                "expected_version": expected_version,
                "source_type": source_type,
            }
        )
        replay = self.repo.replay_campaign_rules_pack_refs(
            owner_user_id=self.owner_user_id,
            campaign_id=campaign_id,
            idempotency_key=idempotency_key,
            request_payload_hash=request_hash,
            source_type=source_type,
        )
        if replay is not None:
            return replay
        await self._validate_rules_pack_refs(normalized)
        return self.repo.replace_campaign_rules_pack_refs(
            owner_user_id=self.owner_user_id,
            campaign_id=campaign_id,
            rules_pack_refs=normalized_dicts,
            expected_version=expected_version,
            idempotency_key=idempotency_key,
            request_payload_hash=request_hash,
            source_type=source_type,
        )

    async def replace_session_rules_pack_refs(
        self,
        session_id: int,
        refs: list[dict[str, Any]],
        expected_version: int,
        idempotency_key: str,
        source_type: str = "user",
    ) -> RulesPackRefReplacementResult:
        self._require_idempotency_key(idempotency_key)
        session = self.repo.get_session(owner_user_id=self.owner_user_id, session_id=session_id)
        normalized = self._normalize_rules_pack_refs(refs, session.active_rules_pack_refs)
        normalized_dicts = [rules_pack_ref_to_dict(ref) for ref in normalized]
        request_hash = canonical_request_hash(
            {
                "target_type": "session",
                "session_id": session_id,
                "rules_pack_refs": self._rules_pack_ref_request_dicts(normalized),
                "expected_version": expected_version,
                "source_type": source_type,
            }
        )
        replay = self.repo.replay_session_rules_pack_refs(
            owner_user_id=self.owner_user_id,
            session_id=session_id,
            idempotency_key=idempotency_key,
            request_payload_hash=request_hash,
            source_type=source_type,
        )
        if replay is not None:
            return replay
        await self._validate_rules_pack_refs(normalized)
        return self.repo.replace_session_rules_pack_refs(
            owner_user_id=self.owner_user_id,
            session_id=session_id,
            rules_pack_refs=normalized_dicts,
            expected_version=expected_version,
            idempotency_key=idempotency_key,
            request_payload_hash=request_hash,
            source_type=source_type,
        )

    def publish_adventure(
        self, session_id: int, media_db: Any, review: adventure.Review, idempotency_key: str,
    ) -> RecordEventsResult:
        """Recover an exact retry from its immutable edition, even after Media changes."""
        self._require_idempotency_key(idempotency_key)
        self.get_session_detail(session_id)
        prior = self.repo.committed_user_events(self.owner_user_id, session_id, idempotency_key)
        if prior is not None:
            if len(prior) != 1 or prior[0].event_type != "adventure.published":
                raise RPGConflictError("idempotency_key_conflict")
            event = prior[0]
            sections = event.event_payload["sections"]
            expected = {
                f"{review.media_id}-{choice.index}": (review.revision, choice.visibility)
                for choice in review.sections
            }
            recorded = {key: (row["revision"], row["visibility"]) for key, row in sections.items()}
            if (
                event.sequence_number != review.expected_last_event_sequence + 1
                or len(expected) != len(review.sections)
                or expected != recorded
            ):
                raise RPGConflictError("idempotency_key_conflict")
            return RecordEventsResult(committed_events=prior, proposal=None)

        return self.record_events(
            session_id, [adventure.publish(media_db, self.owner_user_id, review)], "user",
            review.expected_last_event_sequence, idempotency_key, internal_command="adventure.published",
        )

    def resolve_combat(
        self, session_id: int, command: CombatAction, idempotency_key: str, *, roller: DiceRoller | None = None,
    ) -> dict[str, Any]:
        """Lock the turn and persist a single resolution with its retry receipt."""
        self._require_idempotency_key(idempotency_key)

        def resolve(session: RPGSession) -> dict[str, Any]:
            state = self.get_snapshot(session.id, session.current_snapshot_version).snapshot
            action = resolve_action(state, command, self.adapter_registry.get(session.adapter_key), roller or DiceRoller())
            result = self.record_events(
                session.id, [{"event_type": "combat.resolved", "event_payload": action}],
                "user", command.expected_last_event_sequence, f"combat:{action['action_id']}",
                internal_command="combat.resolved",
            )
            return {"event_id": result.committed_events[0].id, **action}

        return self.repo.resolve_roll_once(
            self.owner_user_id, session_id, "user", idempotency_key,
            canonical_request_hash({"combat": command.model_dump()}), command.expected_last_event_sequence, resolve,
        )

    def resolve_roll(
        self, session_id: int, command: RollRequest | CheckRequest, source_type: str,
        idempotency_key: str, *, roller: DiceRoller | None = None,
    ) -> dict[str, Any]:
        """Generate once, routing the result through the usual session authority policy."""
        self._require_idempotency_key(idempotency_key)
        intent = command.model_dump(exclude_none=True)

        def resolve(session: RPGSession) -> dict[str, Any]:
            actor = None
            rules = None
            gear = 0
            if isinstance(command, CheckRequest):
                current = self.get_snapshot(session.id, session.current_snapshot_version)
                rules = current.snapshot.custom_rules
                if command.actor_id:
                    actor = current.snapshot.actors.get(command.actor_id)
                    gear = equipped_bonus(current.snapshot, command.actor_id, command.attribute)
            if rules:
                result = custom_check(rules, actor, intent, roller or DiceRoller(), gear=gear)
            else:
                result = resolve_command(
                    command, self.adapter_registry.get(session.adapter_key), roller or DiceRoller(), actor=actor, gear=gear,
                )
            roll_id = str(uuid4())
            payload = {"roll_id": roll_id, "result": result}
            recorded = self.record_events(
                session_id, [{"event_type": "roll.recorded", "event_payload": payload}],
                source_type, command.expected_last_event_sequence, f"roll:{roll_id}",
            )
            return {
                **payload,
                "event_id": recorded.committed_events[0].id if recorded.committed_events else None,
                "proposal_id": recorded.proposal.id if recorded.proposal else None,
            }

        return self.repo.resolve_roll_once(
            self.owner_user_id, session_id, source_type, idempotency_key,
            canonical_request_hash(intent), command.expected_last_event_sequence, resolve,
        )

    def record_events(
        self,
        session_id: int,
        events: list[dict[str, Any]],
        source_type: str,
        expected_last_event_sequence: int,
        idempotency_key: str,
        *,
        chat_reply: tuple[str, str] | None = None,
        internal_command: str | None = None,
        participant_id: int | None = None,
        validate_new: Callable[[RPGSnapshotState], None] | None = None,
    ) -> RecordEventsResult:
        self._require_idempotency_key(idempotency_key)
        if not events:
            raise RPGConflictError("events_required")

        session = self.repo.get_session(owner_user_id=self.owner_user_id, session_id=session_id)
        # The owner submits a draft generated outside the linked chat. Treat it
        # as a model proposal even though the submitting account is the owner.
        if any(str(e.get("event_type", "")).strip() == "npc.intent" for e in events):
            if len(events) != 1 or source_type != "user" or participant_id is not None or chat_reply is not None:
                raise RPGValidationError("standalone_npc_intent_required")
            source_type = "model"
        source_actor_id = f"user:{participant_id}" if participant_id else self._source_actor_id(source_type)
        if chat_reply is not None:
            source_actor_id = f"reply:{chat_reply[1]}"
        normalized = [
            validate_event_envelope(
                {
                    **event,
                    "source_type": source_type,
                    "source_actor_id": source_actor_id,
                }
            )
            for event in events
        ]
        for offset, event in enumerate(normalized, start=1):
            if event["event_type"] in {"adventure.published", "combat.resolved"} and event["event_type"] != internal_command:
                raise RPGValidationError("dedicated_command_required")
            if event["event_type"] == "journal.upserted":
                event["event_payload"] = journal_payload(
                    event["event_payload"], session_id, expected_last_event_sequence + offset,
                    source_type == "user" and participant_id is None and chat_reply is None,
                )
            if event["event_type"].startswith("board.") and source_type != "user":
                raise RPGValidationError("board_requires_user")
            if event["event_type"] == "table.message":
                data = event["event_payload"]
                if (
                    source_type != "user" or set(data) != {"message_id", "actor_id", "text"}
                    or not isinstance(data["text"], str) or not 1 <= len(data["text"].strip()) <= 1000
                    or len(data["text"]) > 1000 or len(data["message_id"]) > 120
                    or (participant_id is None and data["actor_id"] != "GM")
                ):
                    raise RPGValidationError("invalid_table_message")
            if event["event_type"] == "recap.accepted":
                validate_recap(event["event_payload"], session_id, expected_last_event_sequence, source_type)
            if event["event_type"] == "actor.upserted" and "sheet" in event["event_payload"]:
                rules = self.get_snapshot(session.id, 0).snapshot.custom_rules
                if rules:
                    validate_actor_sheet("custom", event["event_payload"], rules)
                else:
                    self.adapter_registry.get(session.adapter_key).validate_actor(event["event_payload"])
        decisions = [
            decide_authority(source_type, event["event_type"], session.authority_settings) for event in normalized
        ]
        request_hash = canonical_request_hash(
            {
                "events": normalized,
                "expected_last_event_sequence": expected_last_event_sequence,
                "source_type": source_type,
            }
        )
        if chat_reply is not None or any(decision.action == "proposal" for decision in decisions):
            current = self.repo.get_latest_snapshot(
                owner_user_id=self.owner_user_id,
                session_id=session_id,
            )
            if expected_last_event_sequence == current.last_event_sequence:
                reduce_events(RPGSnapshotState(**current.snapshot_json), normalized)
            proposal = self.repo.create_proposal(
                owner_user_id=self.owner_user_id,
                session_id=session_id,
                base_event_sequence=expected_last_event_sequence,
                base_snapshot_version=current.snapshot_version,
                proposed_events=normalized,
                source_type=source_type,
                source_actor_id=source_actor_id,
                model_metadata={},
                chat_reply=chat_reply,
                idempotency_key=idempotency_key,
                request_payload_hash=request_hash,
            )
            return RecordEventsResult(
                committed_events=[],
                proposal=RPGServiceProposal(
                    id=proposal.id,
                    session_id=session_id,
                    status=proposal.status,
                    proposed_events=proposal.proposed_events,
                ),
            )

        return self._commit_validated_events(
            session=session,
            normalized=normalized,
            expected_last_event_sequence=expected_last_event_sequence,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            proposal_id=None,
            validate_new=validate_new,
        )

    def apply_proposal(
        self,
        session_id: int,
        proposal_id: int,
        expected_last_event_sequence: int,
        idempotency_key: str,
        review_notes: str | None = None,
    ) -> RecordEventsResult:
        self._require_idempotency_key(idempotency_key)
        session = self.repo.get_session(owner_user_id=self.owner_user_id, session_id=session_id)
        proposal = self.repo.get_proposal(owner_user_id=self.owner_user_id, proposal_id=proposal_id)
        if proposal.session_id != session_id:
            raise RPGConflictError("proposal_session_mismatch")
        if expected_last_event_sequence != proposal.base_event_sequence:
            raise RPGConflictError("stale_event_sequence")

        normalized = [validate_event_envelope(event) for event in proposal.proposed_events]
        request_hash = canonical_request_hash(
            {
                "proposal_id": proposal_id,
                "expected_last_event_sequence": expected_last_event_sequence,
                "events": normalized,
                "review_notes": review_notes,
            }
        )
        if proposal.status == "applied":
            return self._commit_validated_events(
                session=session,
                normalized=normalized,
                expected_last_event_sequence=proposal.base_event_sequence,
                idempotency_key=idempotency_key,
                request_hash=request_hash,
                proposal_id=proposal_id,
                proposal_review_notes=review_notes,
            )
        if proposal.status != "pending":
            raise RPGConflictError("proposal_not_pending")
        if proposal.base_event_sequence != session.last_event_sequence:
            self.repo.mark_proposal_conflicted(self.owner_user_id, proposal_id)
            raise RPGConflictError("proposal_base_sequence_conflict")

        return self._commit_validated_events(
            session=session,
            normalized=normalized,
            expected_last_event_sequence=proposal.base_event_sequence,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            proposal_id=proposal_id,
            proposal_review_notes=review_notes,
        )

    def reject_proposal(
        self,
        session_id: int,
        proposal_id: int,
        idempotency_key: str,
        review_notes: str | None = None,
    ) -> RPGServiceProposal:
        self._require_idempotency_key(idempotency_key)
        proposal = self.repo.get_proposal(owner_user_id=self.owner_user_id, proposal_id=proposal_id)
        if proposal.session_id != session_id:
            raise RPGConflictError("proposal_session_mismatch")
        rejected = self.repo.mark_proposal_rejected(
            owner_user_id=self.owner_user_id,
            proposal_id=proposal_id,
            idempotency_key=idempotency_key,
            review_notes=review_notes,
        )
        return RPGServiceProposal(
            id=rejected.id,
            session_id=session_id,
            status=rejected.status,
            proposed_events=rejected.proposed_events,
        )

    def get_snapshot(self, session_id: int, snapshot_version: int | None = None) -> SnapshotResult:
        if snapshot_version is not None:
            record = self.repo.get_snapshot_by_version(
                owner_user_id=self.owner_user_id,
                session_id=session_id,
                snapshot_version=snapshot_version,
            )
        else:
            record = self.repo.get_latest_snapshot(
                owner_user_id=self.owner_user_id,
                session_id=session_id,
            )
        return SnapshotResult(
            snapshot_version=record.snapshot_version,
            last_event_sequence=record.last_event_sequence,
            snapshot=RPGSnapshotState(**record.snapshot_json),
            diagnostics=record.diagnostics_json,
        )

    def list_campaigns(
        self,
        *,
        status: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[RPGCampaign], int]:
        return self.repo.list_campaigns(
            owner_user_id=self.owner_user_id,
            status=status,
            limit=limit,
            offset=offset,
        )

    def get_campaign_detail(self, campaign_id: int) -> tuple[RPGCampaign, int]:
        campaign = self.repo.get_campaign(owner_user_id=self.owner_user_id, campaign_id=campaign_id)
        session_count = self.repo.count_campaign_sessions(
            owner_user_id=self.owner_user_id,
            campaign_id=campaign_id,
        )
        return campaign, session_count

    def list_sessions(
        self,
        *,
        campaign_id: int | None = None,
        status: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[RPGSession], int]:
        if campaign_id is not None:
            self.repo.get_campaign(owner_user_id=self.owner_user_id, campaign_id=campaign_id)
        return self.repo.list_sessions(
            owner_user_id=self.owner_user_id,
            campaign_id=campaign_id,
            status=status,
            limit=limit,
            offset=offset,
        )

    def get_session_detail(self, session_id: int) -> tuple[RPGSession, int]:
        session = self.repo.get_session(owner_user_id=self.owner_user_id, session_id=session_id)
        pending_proposal_count = self.repo.count_pending_proposals(
            owner_user_id=self.owner_user_id,
            session_id=session_id,
        )
        return session, pending_proposal_count

    def draft_recap(self, session_id: int, start: int, end: int) -> dict[str, Any]:
        """Draft a deterministic, editable recap of an inclusive range without committing it."""
        session = self.repo.get_session(self.owner_user_id, session_id)
        if not 1 <= start <= end <= session.last_event_sequence or end - start >= 100:
            raise RPGValidationError("invalid_recap_range")
        events = self.list_events(session_id, after_sequence=start - 1, limit=end - start + 1)
        return {
            "source_session_id": session_id, "start": start, "end": end,
            "text": summarize(events), "base_event_sequence": session.last_event_sequence,
        }

    def list_events(
        self,
        session_id: int,
        *,
        after_sequence: int = 0,
        limit: int = 50,
        source_type: str | None = None,
        event_type: str | None = None,
    ) -> list[RPGSessionEvent]:
        # Existence/ownership check: foreign or unknown session ids 404.
        self.repo.get_session(owner_user_id=self.owner_user_id, session_id=session_id)
        return self.repo.list_events(
            owner_user_id=self.owner_user_id,
            session_id=session_id,
            after_sequence=after_sequence,
            limit=limit,
            source_type=source_type,
            event_type=event_type,
        )

    def list_proposals(
        self,
        session_id: int,
        *,
        status: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[RPGProposalRecord], int]:
        # Existence/ownership check: foreign or unknown session ids 404.
        self.repo.get_session(owner_user_id=self.owner_user_id, session_id=session_id)
        return self.repo.list_proposals(
            owner_user_id=self.owner_user_id,
            session_id=session_id,
            status=status,
            limit=limit,
            offset=offset,
        )

    def update_campaign(
        self,
        campaign_id: int,
        *,
        title: str | None = None,
        description: str | None = None,
        status: str | None = None,
        expected_version: int,
        idempotency_key: str,
        generation_config: GenerationConfig | None = None,
        generation_request: GenerationRequest | None = None,
        change_rules: bool = False,
        custom_rules: dict[str, Any] | None = None,
    ) -> CampaignUpdateResult:
        self._require_idempotency_key(idempotency_key)
        selected = definition(custom_rules) if change_rules and custom_rules is not None else None
        request_hash = canonical_request_hash(
            {
                "target_type": "campaign",
                "campaign_id": campaign_id,
                "title": title,
                "description": description,
                **({"custom_rules": selected} if change_rules else {}),
                **({"generation_config": generation_config.model_dump()} if generation_config else {}),
                **({"generation_request": generation_request.model_dump()} if generation_request else {}),
                "status": status,
                "expected_version": expected_version,
                "source_type": "user",
            }
        )
        return self.repo.update_campaign(
            owner_user_id=self.owner_user_id,
            campaign_id=campaign_id,
            title=title,
            description=description,
            change_rules=change_rules,
            generation_config=generation_config,
            generation_request=generation_request,
            custom_rules=selected,
            status=status,
            expected_version=expected_version,
            idempotency_key=idempotency_key,
            request_payload_hash=request_hash,
            source_type="user",
        )

    def update_session(
        self,
        session_id: int,
        *,
        title: str | None = None,
        status: str | None = None,
        expected_version: int,
        idempotency_key: str,
        change_chat: bool = False,
        linked_chat_id: str | None = None,
    ) -> SessionUpdateResult:
        self._require_idempotency_key(idempotency_key)
        request_hash = canonical_request_hash(
            {
                "target_type": "session",
                "session_id": session_id,
                **({"linked_chat_id": linked_chat_id} if change_chat else {}),
                "title": title,
                "status": status,
                "expected_version": expected_version,
                "source_type": "user",
            }
        )
        return self.repo.update_session(
            change_chat=change_chat,
            linked_chat_id=linked_chat_id,
            owner_user_id=self.owner_user_id,
            session_id=session_id,
            title=title,
            status=status,
            expected_version=expected_version,
            idempotency_key=idempotency_key,
            request_payload_hash=request_hash,
            source_type="user",
        )

    def replace_authority_settings(
        self,
        session_id: int,
        *,
        authority_settings: dict[str, Any],
        expected_version: int,
        idempotency_key: str,
    ) -> SessionUpdateResult:
        self._require_idempotency_key(idempotency_key)
        normalized_settings = self._validate_authority_settings(authority_settings)
        request_hash = canonical_request_hash(
            {
                "target_type": "session",
                "session_id": session_id,
                "authority_settings": normalized_settings,
                "expected_version": expected_version,
                "source_type": "user",
            }
        )
        return self.repo.update_session_authority_settings(
            owner_user_id=self.owner_user_id,
            session_id=session_id,
            authority_settings=normalized_settings,
            expected_version=expected_version,
            idempotency_key=idempotency_key,
            request_payload_hash=request_hash,
            source_type="user",
        )

    _MAX_MODEL_AUTO_COMMIT_EVENT_TYPES = 50

    @classmethod
    def _validate_authority_settings(cls, settings: dict[str, Any]) -> dict[str, Any]:
        expected_keys = {
            "import_auto_commit",
            "mcp_auto_commit",
            "model_auto_commit",
            "model_auto_commit_event_types",
        }
        if set(settings) != expected_keys:
            raise RPGValidationError("authority_settings_fields")
        for field in ("import_auto_commit", "mcp_auto_commit", "model_auto_commit"):
            if not isinstance(settings[field], bool):
                raise RPGValidationError(f"{field}_must_be_boolean")
        event_types = settings["model_auto_commit_event_types"]
        if not isinstance(event_types, list) or not all(isinstance(item, str) for item in event_types):
            raise RPGValidationError("model_auto_commit_event_types_must_be_strings")
        if len(event_types) > cls._MAX_MODEL_AUTO_COMMIT_EVENT_TYPES:
            raise RPGValidationError("model_auto_commit_event_types_too_many")
        unknown = set(event_types) - set(SUPPORTED_EVENT_TYPES)
        if unknown:
            raise RPGValidationError("unknown_event_types")
        return {
            "import_auto_commit": settings["import_auto_commit"],
            "mcp_auto_commit": settings["mcp_auto_commit"],
            "model_auto_commit": settings["model_auto_commit"],
            "model_auto_commit_event_types": list(dict.fromkeys(event_types)),
        }

    def rebuild_snapshot(self, session_id: int, *, idempotency_key: str) -> SnapshotRebuildResult:
        self._require_idempotency_key(idempotency_key)
        request_hash = canonical_request_hash(
            {
                "target_type": "session",
                "session_id": session_id,
                "operation": "snapshot_rebuild",
                "source_type": "user",
            }
        )
        return self.repo.rebuild_session_snapshot(
            owner_user_id=self.owner_user_id,
            session_id=session_id,
            reduce_fn=lambda start, events: reduce_events(start, events, replay=True),
            idempotency_key=idempotency_key,
            request_payload_hash=request_hash,
            source_type="user",
        )

    async def lookup_rules(
        self,
        session_id: int,
        query: str,
        mode: str = "lookup",
        answer_options: RulesAnswerOptions | None = None,
    ) -> RuleLookupResult:
        session = self.repo.get_session(owner_user_id=self.owner_user_id, session_id=session_id)
        pinned = self.get_snapshot(session_id, 0).snapshot.custom_rules
        return await self.rules_lookup_service.lookup(
            owner_user_id=self.owner_user_id,
            adapter_key="custom" if pinned else session.adapter_key,
            query=query,
            linked_rules_pack_refs=session.active_rules_pack_refs,
            excluded_media_ids=frozenset(
                item["media_id"] for item in self.get_snapshot(session_id).snapshot.adventure.values()
            ),
            mode=mode,  # type: ignore[arg-type]
            answer_options=answer_options,
        )

    async def build_context(
        self,
        session_id: int,
        query: str | None = None,
        max_chars: int = MAX_RPG_CONTEXT_CHARS,
    ) -> SessionContext:
        bounded_max_chars = min(max(int(max_chars), 1000), MAX_RPG_CONTEXT_CHARS)
        session = self.repo.get_session(owner_user_id=self.owner_user_id, session_id=session_id)
        snapshot = self.get_snapshot(session_id).snapshot
        rules_results = []
        rules_diagnostics: dict[str, Any] = {}
        if query and query.strip():
            try:
                rules_lookup = await self.lookup_rules(session_id, query, mode="lookup")
            except RPGValidationError as exc:
                rules_diagnostics = {
                    "lookup_error": str(exc),
                    "retrieval_result_count": 0,
                    "skipped_refs": [],
                }
            else:
                rules_results = rules_lookup.results
                rules_diagnostics = dict(rules_lookup.diagnostics)
        return SessionContextBuilder(max_chars=bounded_max_chars).build(
            adapter_key=session.adapter_key,
            session_title=session.title,
            snapshot=snapshot,
            rules_results=rules_results,
            rules_diagnostics=rules_diagnostics,
            query=query,
        )

    def _commit_validated_events(
        self,
        session: RPGSession,
        normalized: list[dict[str, Any]],
        expected_last_event_sequence: int,
        idempotency_key: str,
        request_hash: str,
        proposal_id: int | None,
        proposal_review_notes: str | None = None,
        validate_new: Callable[[RPGSnapshotState], None] | None = None,
    ) -> RecordEventsResult:
        current = self.repo.get_latest_snapshot(
            owner_user_id=self.owner_user_id,
            session_id=session.id,
        )

        def next_snapshot() -> dict[str, Any]:
            state = RPGSnapshotState(**current.snapshot_json)
            if validate_new is not None:
                validate_new(state)
            return asdict(reduce_events(state, normalized))

        committed = self.repo.commit_events_and_snapshot(
            owner_user_id=self.owner_user_id,
            session_id=session.id,
            expected_last_event_sequence=expected_last_event_sequence,
            base_snapshot_version=current.snapshot_version,
            events=normalized,
            snapshot=next_snapshot,
            diagnostics={"applied_event_count": len(normalized)},
            idempotency_key=idempotency_key,
            request_payload_hash=request_hash,
            adapter_key=session.adapter_key,
            adapter_version=session.adapter_version,
            proposal_id=proposal_id,
            proposal_review_notes=proposal_review_notes,
        )
        return RecordEventsResult(committed_events=committed.events, proposal=None)

    @staticmethod
    def _require_idempotency_key(idempotency_key: str) -> None:
        if not idempotency_key:
            raise RPGConflictError("idempotency_key_required")

    def _prepare_session_rules_pack_refs(
        self,
        active_rules_pack_refs: list[dict[str, Any]] | None,
        campaign: RPGCampaign,
    ) -> list[dict[str, Any]]:
        if active_rules_pack_refs is None:
            return [dict(ref) for ref in campaign.linked_rules_pack_refs]
        if not active_rules_pack_refs:
            return []

        normalized = self._normalize_rules_pack_refs(active_rules_pack_refs, existing_refs=[])
        return [rules_pack_ref_to_dict(ref) for ref in normalized]

    def _validate_explicit_session_rules_pack_refs(
        self,
        active_rules_pack_refs: list[dict[str, Any]] | None,
        active_refs: list[dict[str, Any]],
    ) -> None:
        if not active_rules_pack_refs:
            return
        refs = [rules_pack_ref_from_dict(ref) for ref in active_refs]
        if any(ref.enabled for ref in refs):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(self._validate_rules_pack_refs(refs))
            else:
                raise RPGValidationError("rules_source_validation_requires_async_context")

    def _session_rules_pack_refs_request(
        self,
        active_rules_pack_refs: list[dict[str, Any]] | None,
        active_refs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if active_rules_pack_refs is None:
            return {"mode": "campaign_default"}
        if not active_rules_pack_refs:
            return {"mode": "explicit", "refs": []}
        refs = [rules_pack_ref_from_dict(ref) for ref in active_refs]
        return {"mode": "explicit", "refs": self._rules_pack_ref_request_dicts(refs)}

    @staticmethod
    def _normalize_rules_pack_refs(
        refs: list[dict[str, Any]],
        existing_refs: list[dict[str, Any]],
    ) -> list[RulesPackRef]:
        return normalize_rules_pack_ref_payloads(
            refs,
            existing_refs=existing_refs,
            now=datetime.now(timezone.utc),
        )

    @staticmethod
    def _rules_pack_ref_request_dicts(refs: list[RulesPackRef]) -> list[dict[str, Any]]:
        return [
            {
                "ref_id": ref.ref_id,
                "source_type": ref.source_type,
                "source_id": ref.source_id,
                "display_name": ref.display_name,
                "enabled": ref.enabled,
                "metadata": dict(ref.metadata),
            }
            for ref in refs
        ]

    async def _validate_rules_pack_refs(self, refs: list[RulesPackRef]) -> None:
        enabled_refs = [ref for ref in refs if ref.enabled]
        if not enabled_refs:
            return
        if self.rules_source_validator is None:
            raise RPGValidationError("rules_source_validator_required")

        for ref in enabled_refs:
            if ref.source_type == "media_item":
                validation = await self.rules_source_validator.validate_media_item(
                    self.owner_user_id,
                    ref.source_id,
                )
            else:
                validation = await self.rules_source_validator.validate_media_collection(
                    self.owner_user_id,
                    ref.source_id,
                )
            if not validation.readable:
                raise RPGValidationError("rules_pack_source_unreadable")

    def _source_actor_id(self, source_type: str) -> str | None:
        if source_type in {"user", "mcp"}:
            return f"{source_type}:{self.owner_user_id}"
        return None
