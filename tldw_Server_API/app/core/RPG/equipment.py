"""Owner-controlled inventory transitions and sheet effects, shared by play and replay."""

from copy import deepcopy
from dataclasses import replace
from typing import Any, Literal

from pydantic import ConfigDict, Field, ValidationError, field_validator

from .constants import RPG_ADAPTER_DND5E_SRD, RPG_ADAPTER_PF2E
from .errors import RPGValidationError
from .models import RPGSnapshotState
from .progression import Command, Identifier, Text
from .sheets import validate_sheet


class Item(Command):
    """Identify a stack and the actor expected to hold it."""

    # The original log preserves whitespace on existing identifiers.
    model_config = ConfigDict(str_strip_whitespace=False)
    item_id: Identifier
    actor_id: Identifier


class Acquire(Item):
    """Plain gear, a bonus on a named check or a consumable restoring a named pool."""

    name: Text

    @field_validator("item_id", "name")
    @classmethod
    def require_canonical_value(cls, value: str) -> str:
        """New item identifiers and labels must not have surrounding spaces."""
        if not value or value.strip() != value:
            raise ValueError("noncanonical_item")
        return value

    quantity: int = Field(ge=1, le=9999)
    attribute: Identifier | None = None
    bonus: int | None = Field(default=None, ge=1, le=3)
    resource: Identifier | None = None
    restore: int | None = Field(default=None, ge=1, le=100)


class Equip(Item):
    """Place an individual item in an available slot."""

    slot: Literal["hand", "body", "charm"]


class Transfer(Item):
    """Move a stack, assigning a fresh identifier only when splitting it."""

    to_actor_id: Identifier
    quantity: int = Field(ge=1, le=9999)
    new_item_id: Identifier | None = None


EQUIPMENT: dict[str, type[Item]] = {
    "inventory.acquired": Acquire,
    "inventory.equipped": Equip,
    "inventory.unequipped": Item,
    "inventory.transferred": Transfer,
    "inventory.consumed": Item,
}


def check_legacy_item(state: RPGSnapshotState, data: dict[str, Any]) -> None:
    """Legacy notes can describe items, but cannot mint effects or rewrite a stack."""
    existing = state.inventory.get(data["item_id"], {})
    quantity = data.get("quantity", 1)
    if (
        {"bonus", "slot", "restore", "gear_system"}.intersection(data)
        or data["item_id"] in state.managed_items
        or ("actor_id" in data and (not isinstance(data["actor_id"], str) or data["actor_id"] not in state.actors))
        or type(quantity) is not int
        or not 1 <= quantity <= 9999
        or (existing and {"actor_id", "quantity"}.intersection(data))
        or data["item_id"].strip() != data["item_id"]
    ):
        raise RPGValidationError("use_inventory_commands")


def _sheet(state: RPGSnapshotState, actor_id: str) -> dict[str, Any]:
    """Read only a valid persisted sheet, including the pinned custom definition."""
    sheet = state.actors.get(actor_id, {}).get("sheet")
    if not isinstance(sheet, dict) or not isinstance(sheet.get("system"), str):
        raise RPGValidationError("inventory_requires_sheet")
    return validate_sheet(sheet["system"], sheet, state.custom_rules)


def _compatible(item: dict[str, Any], sheet: dict[str, Any]) -> None:
    """Effects may reference only a real attribute or pool, never both."""
    if (
        ("attribute" in item) != ("bonus" in item)
        or ("resource" in item) != ("restore" in item)
        or ("attribute" in item and ("resource" in item or item["attribute"] not in sheet["attributes"]))
        or ("resource" in item and item["resource"] not in sheet["resources"])
        or item.get("gear_system") != sheet["system"]
    ):
        raise RPGValidationError("invalid_equipment_effect")


def reduce_inventory(state: RPGSnapshotState, kind: str, data: dict[str, Any]) -> RPGSnapshotState:
    """Apply a validated command without mutating a prior receipt or snapshot."""
    try:
        cmd = EQUIPMENT[kind].model_validate(data)
    except ValidationError as exc:
        raise RPGValidationError("invalid_inventory_command") from exc
    key = cmd.item_id
    sheet = _sheet(state, cmd.actor_id)
    inventory = state.inventory.copy()
    managed = state.managed_items.copy()
    if isinstance(cmd, Acquire):
        if key in inventory:
            raise RPGValidationError("duplicate_item_id")
        item = {**cmd.model_dump(exclude_none=True), "gear_system": sheet["system"]}
        _compatible(item, sheet)
        managed[key] = sheet["system"]
        return replace(state, inventory={**inventory, key: item}, managed_items=managed)

    item = inventory.get(key, {}).copy()
    count = item.get("quantity", 1)
    if item.get("actor_id") != cmd.actor_id or type(count) is not int or not 1 <= count <= 9999:
        raise RPGValidationError("inventory_owner_or_quantity")
    if key not in managed:
        # Old inventory metadata has never been an executable effect.
        for field in ("attribute", "bonus", "resource", "restore", "slot"):
            item.pop(field, None)
        item.update(gear_system=sheet["system"], quantity=count)
        managed[key] = sheet["system"]
    inventory[key] = item
    if kind == "inventory.unequipped":
        if not item.pop("slot", None):
            raise RPGValidationError("not_equipped")
        return replace(state, inventory=inventory)
    if item.get("slot"):
        raise RPGValidationError("unequip_first")
    _compatible(item, sheet)
    if isinstance(cmd, Equip):
        if (
            count != 1
            or "resource" in item
            or (cmd.slot == "body" and sheet["system"] not in (RPG_ADAPTER_DND5E_SRD, RPG_ADAPTER_PF2E))
            or any(
                managed.get(other_id) == sheet["system"]
                and row.get("actor_id") == cmd.actor_id
                and row.get("slot") == cmd.slot
                for other_id, row in inventory.items()
            )
        ):
            raise RPGValidationError("invalid_equipment_slot")
        item["slot"] = cmd.slot
    elif isinstance(cmd, Transfer):
        _compatible(item, _sheet(state, cmd.to_actor_id))
        if cmd.to_actor_id == cmd.actor_id or cmd.quantity > count:
            raise RPGValidationError("invalid_item_transfer")
        if cmd.quantity == count:
            if cmd.new_item_id:
                raise RPGValidationError("unexpected_split_id")
            item["actor_id"] = cmd.to_actor_id
        else:
            if not cmd.new_item_id or cmd.new_item_id.strip() != cmd.new_item_id or cmd.new_item_id in inventory:
                raise RPGValidationError("fresh_split_id_required")
            managed[cmd.new_item_id] = sheet["system"]
            item["quantity"] -= cmd.quantity
            inventory[cmd.new_item_id] = {
                **item,
                "actor_id": cmd.to_actor_id,
                "item_id": cmd.new_item_id,
                "quantity": cmd.quantity,
            }
    else:
        if "resource" not in item:
            raise RPGValidationError("item_not_consumable")
        actor = deepcopy(state.actors[cmd.actor_id])
        pool = actor["sheet"]["resources"][item["resource"]]
        if pool["current"] >= pool["maximum"]:
            raise RPGValidationError("resource_full")
        pool["current"] = min(pool["maximum"], pool["current"] + item["restore"])
        item["quantity"] -= 1
        state = replace(state, actors={**state.actors, cmd.actor_id: actor})
    return replace(state, inventory=inventory, managed_items=managed)


def equipped_bonus(state: RPGSnapshotState, actor_id: str, attribute: str | None) -> int:
    """Sum active effects for the selected sheet only. Lower wins in roll-under games."""
    if not attribute:
        return 0
    bonus: int = sum(
        row["bonus"]
        for key, row in state.inventory.items()
        if key in state.managed_items
        and row.get("actor_id") == actor_id
        and row.get("slot")
        and row.get("attribute") == attribute
        and row.get("quantity") == 1
    )
    return -bonus if (state.custom_rules or {}).get("comparison") == "at_most" else bonus
