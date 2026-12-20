"""Shared sessions expose an allowlisted view, never an owner's private history."""

from typing import Any
from uuid import NAMESPACE_URL, uuid5

from tldw_Server_API.app.core.RPG.adventure import visible_passages
from tldw_Server_API.app.core.RPG.atlas import public_atlas
from tldw_Server_API.app.core.RPG.errors import RPGNotFoundError, RPGValidationError
from tldw_Server_API.app.core.RPG.events import canonical_request_hash
from tldw_Server_API.app.core.RPG.models import RPGSnapshotState
from tldw_Server_API.app.core.RPG.service import RPGService


class PartyService:
    """All methods operate on a GM-owned repository. Guests can view, post and move."""

    def __init__(self, gm: RPGService):
        self.gm = gm
        self.owner = gm.owner_user_id

    def roster(self, sid: int) -> dict[str, Any]:
        """Return grants for one session, without exposing the other campaign settings."""
        session = self.gm.repo.get_session(self.owner, sid)
        campaign = self.gm.repo.get_campaign(self.owner, session.campaign_id)
        members = campaign.settings.get("party", {}).get(str(sid), {})
        return {"owner_id": self.owner, "session_id": sid, "version": campaign.version,
                "members": list(members.values())}

    def grant(
        self, sid: int, uid: int, role: str, actor_ids: list[str], version: int, key: str,
    ) -> dict[str, Any]:
        """Assign or revoke session membership with a versioned owner write."""
        session = self.gm.repo.get_session(self.owner, sid)
        if (
            uid == self.owner or uid <= 0 or role not in {"player", "spectator", "revoke"}
            or (role == "player") != bool(actor_ids) or len(set(actor_ids)) != len(actor_ids)
            or len(actor_ids) > 20 or not key.strip()
        ):
            raise RPGValidationError("invalid_party_member")
        actors = self.gm.get_snapshot(sid).snapshot.actors
        if any(a not in actors or a == "GM" or len(a) > 120 for a in actor_ids):
            raise RPGValidationError("invalid_party_actor")
        grant = {"user_id": uid, "role": role, "actor_ids": actor_ids}
        self.gm.repo.update_campaign(
            self.owner, session.campaign_id, party_change=(sid, grant), expected_version=version,
            idempotency_key=key, request_payload_hash=canonical_request_hash({
                "party": grant, "session_id": sid, "version": version,
            }), source_type="user",
        )
        return self.roster(sid)

    def _member(self, sid: int, uid: int) -> dict[str, Any]:
        session = self.gm.repo.get_session(self.owner, sid)
        campaign = self.gm.repo.get_campaign(self.owner, session.campaign_id)
        if campaign.status != "active" or session.status != "active":
            raise RPGNotFoundError("shared_session_unavailable")
        return self._grant(campaign.settings, sid, uid)

    @staticmethod
    def _grant(settings: dict[str, Any], sid: int, uid: int) -> dict[str, Any]:
        """Require the caller's explicit grant for this session."""
        member = settings.get("party", {}).get(str(sid), {}).get(str(uid))
        if not isinstance(member, dict) or not member:
            raise RPGNotFoundError("shared_session_unavailable")
        return member

    def view(self, sid: int, uid: int) -> dict[str, Any]:
        """Project just the assigned characters, public table messages and visible turn."""
        settings, current = self.gm.repo.get_party_snapshot(self.owner, sid)
        member = self._grant(settings, sid, uid)
        state = RPGSnapshotState(**current.snapshot_json)
        public = [token for token in state.board.get("tokens", []) if token["hidden"] is False]
        actors = {token["actor_id"]: {"name": token["label"]} for token in public}
        authors = {m["actor_id"] for m in state.table_messages if m["actor_id"] != "GM"}
        for key in (set(member["actor_ids"]) | authors) - actors.keys():
            name = state.actors.get(key, {}).get("name")
            actors[key] = {"name": name if isinstance(name, str) else key}
        encounter = state.encounter if state.encounter.get("active") else {}
        turn = encounter.get("current")
        passages = visible_passages(state, member["role"])
        return {
            **({"tactical": True} if encounter.get("tactical") else {}),
            **({"atlas": public_atlas(state.atlas)} if state.atlas else {}),
            **({"adventure": passages} if passages else {}),
            "owner_id": self.owner, "session_id": sid, "role": member["role"],
            "actor_ids": member["actor_ids"], "actors": actors,
            "board": {**state.board, "tokens": public} if state.board else None,
            "messages": state.table_messages, "last_event_sequence": current.last_event_sequence,
            "round": encounter.get("round"), "current": turn if turn in actors else None,
        }

    def action(self, sid: int, uid: int, actor_id: str, text: str, sequence: int, key: str) -> dict[str, Any]:
        """Serialize revocation with admission, and namespace player retries by identity."""
        with self.gm.repo.party_write(self.owner, sid):
            member = self._member(sid, uid)
            if member["role"] != "player" or actor_id not in member["actor_ids"]:
                raise RPGNotFoundError("shared_session_unavailable")
            if not key.strip():
                raise RPGValidationError("idempotency_key_required")
            operation = f"player:{uid}:{key}"
            message_id = str(uuid5(NAMESPACE_URL, f"{self.owner}/{sid}/{operation}"))
            event = {"event_type": "table.message", "event_payload": {
                "message_id": message_id, "actor_id": actor_id, "text": text,
            }}
            result = self.gm.record_events(sid, [event], "user", sequence, operation, participant_id=uid)
            return {"sequence_number": result.committed_events[0].sequence_number}


    def move(
        self, sid: int, uid: int, board_id: str, actor_id: str, x: int, y: int, sequence: int, key: str,
    ) -> dict[str, Any]:
        """Serialize each player move with grants, revocations and encounter turns."""
        with self.gm.repo.party_write(self.owner, sid):
            member = self._member(sid, uid)
            if member["role"] != "player" or actor_id not in member["actor_ids"]:
                raise RPGNotFoundError("shared_session_unavailable")

            def check_move(state: RPGSnapshotState) -> None:
                """Check mutable board rules only after the repository rules out replay."""
                if (
                    state.board.get("board_id") != board_id
                    or not any(t["actor_id"] == actor_id and not t["hidden"] for t in state.board["tokens"])
                    or (state.encounter.get("active") and state.encounter["current"] != actor_id)
                ):
                    raise RPGNotFoundError("shared_session_unavailable")

            if not key.strip():
                raise RPGValidationError("idempotency_key_required")
            event = {"event_type": "board.moved", "event_payload": {
                "board_id": board_id, "actor_id": actor_id, "x": x, "y": y,
            }}
            result = self.gm.record_events(
                sid, [event], "user", sequence, f"move:{uid}:{key}", participant_id=uid, validate_new=check_move,
            )
            return {"sequence_number": result.committed_events[0].sequence_number}
