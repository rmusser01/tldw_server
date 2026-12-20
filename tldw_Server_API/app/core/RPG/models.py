from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

RPGSourceType = Literal["user", "system", "mcp", "model", "import"]


@dataclass(frozen=True, slots=True)
class RuleLicenseSummary:
    license_name: str
    source_title: str
    source_url: str
    attribution_required: bool
    commercial_use_allowed: bool
    notes: str = ""


@dataclass(frozen=True, slots=True)
class RuleAdapterInfo:
    adapter_key: str
    adapter_version: str
    display_name: str
    status: str
    source_version: str
    bundled_snippet_policy: str
    license_summary: RuleLicenseSummary
    mechanics_tags: dict[str, str]


@dataclass(frozen=True, slots=True)
class RuleCitation:
    adapter_key: str
    source_title: str
    source_url: str
    license: str
    license_url: str | None
    attribution: str
    trust_level: str
    content_hash: str
    snippet_id: str
    source_version: str
    content_pack_version: str


@dataclass(frozen=True, slots=True)
class DiceRollResult:
    expression: str
    values: list[int]
    modifier: int
    total: int
    dice_count: int
    sides: int | None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CheckResult:
    check_label: str
    mechanics: str
    roll: DiceRollResult
    target: int | None
    success: bool | None
    margin: int | None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RPGCampaign:
    id: int
    owner_user_id: int
    title: str
    description: str | None
    default_adapter_key: str
    default_adapter_version: str
    settings: dict[str, Any]
    linked_rules_pack_refs: list[dict[str, Any]]
    version: int
    status: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class RPGSession:
    id: int
    campaign_id: int
    owner_user_id: int
    title: str
    status: str
    adapter_key: str
    adapter_version: str
    authority_settings: dict[str, Any]
    linked_chat_id: str | int | None
    active_rules_pack_refs: list[dict[str, Any]]
    current_snapshot_version: int
    last_event_sequence: int
    version: int
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class RPGSessionEvent:
    id: int
    session_id: int
    owner_user_id: int
    sequence_number: int
    event_type: str
    event_payload: dict[str, Any]
    source_type: RPGSourceType
    source_actor_id: str | None
    source_label: str | None
    operation_id: int | None
    event_schema_version: str
    adapter_key: str
    adapter_version: str
    proposal_id: int | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class RPGSnapshotState:
    scene: dict[str, Any] = field(default_factory=dict)
    encounter: dict[str, Any] = field(default_factory=dict)
    actors: dict[str, dict[str, Any]] = field(default_factory=dict)
    resources: dict[str, dict[str, Any]] = field(default_factory=dict)
    clocks: dict[str, dict[str, Any]] = field(default_factory=dict)
    rolls: list[dict[str, Any]] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    recap: str = ""
    memory: list[dict[str, Any]] = field(default_factory=list)
    journal: dict[str, dict[str, Any]] = field(default_factory=dict)
    board: dict[str, Any] = field(default_factory=dict)
    table_messages: list[dict[str, Any]] = field(default_factory=list)
    custom_rules: dict[str, Any] | None = None
    quests: dict[str, dict[str, Any]] = field(default_factory=dict)
    adventure: dict[str, Any] = field(default_factory=dict)
    atlas: dict[str, Any] = field(default_factory=dict)
    calendar: dict[str, Any] = field(default_factory=dict)
    quest_plans: dict[str, dict[str, Any]] = field(default_factory=dict)
    npcs: dict[str, dict[str, Any]] = field(default_factory=dict)
    npc_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    inventory: dict[str, dict[str, Any]] = field(default_factory=dict)
    managed_items: dict[str, str] = field(default_factory=dict)
    locations: dict[str, dict[str, Any]] = field(default_factory=dict)
    factions: dict[str, dict[str, Any]] = field(default_factory=dict)
    rules_references: list[dict[str, Any]] = field(default_factory=list)
    unresolved_rulings: dict[str, dict[str, Any]] = field(default_factory=dict)

    def for_continuation(self) -> RPGSnapshotState:
        """Project durable party and world data for serialization into a new session."""
        return RPGSnapshotState(
            board=self.board, memory=self.memory, journal=self.journal, custom_rules=self.custom_rules,
            encounter=self.encounter if self.encounter.get("active") else {},
            scene=self.scene, actors=self.actors, resources=self.resources,
            adventure=self.adventure,
            atlas=self.atlas,
            calendar=self.calendar, clocks=self.clocks, quest_plans=self.quest_plans,
            quests=self.quests, npcs=self.npcs, npc_profiles=self.npc_profiles,
            inventory=self.inventory, managed_items=self.managed_items, locations=self.locations, factions=self.factions,
            unresolved_rulings=self.unresolved_rulings,
        )


@dataclass(frozen=True, slots=True)
class RPGSnapshotRecord:
    id: int
    session_id: int
    owner_user_id: int
    snapshot_version: int
    last_event_sequence: int
    reducer_version: str
    snapshot_schema_version: str
    snapshot_json: dict[str, Any]
    diagnostics_json: dict[str, Any]
    created_at: datetime
