import React, { useState } from "react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import { record } from "./Roll"
import { entities, label, type World } from "./solo-state"
import { field, heading, panel, useRpgWrite } from "./workspace-data"

type Props = { session: RpgSession; state: World; readOnly: boolean }
type Holder = { id: string; name: string; attributes: World; resources: World }
type Send = (event_type: string, payload: World) => void

const slots = {
  hand: "Equip in hand",
  charm: "Equip as charm",
  body: "Equip on body"
}

export function Inventory({ session, state, readOnly }: Props) {
  const write = useRpgWrite({ preserveRetryOnRefresh: true })
  const [selection, select] = useState("hero")
  const system = session.custom_rules ? "custom" : session.adapter_key
  const actors = entities(state.actors).flatMap(({ id, name, item }) => {
    const sheet = item.sheet
    return record(sheet) &&
      sheet.system === system &&
      record(sheet.attributes) &&
      record(sheet.resources)
      ? [{ id, name, attributes: sheet.attributes, resources: sheet.resources }]
      : []
  })
  const actor = actors.find((a) => a.id === selection) ?? actors[0]
  const managed = state.managed_items
  const items = entities(state.inventory)
    .filter(({ item }) => item.actor_id === actor?.id && item.quantity !== 0)
    .map(({ id, name, item }) => {
      // Historical item metadata is arbitrary. Only the separate registry grants effects.
      const gear: World =
        record(managed) && Object.hasOwn(managed, id) && managed[id] === system
          ? item
          : { quantity: item.quantity }
      return { id, name, gear }
    })
  const free = Object.entries(slots).filter(
    ([slot]) =>
      (slot !== "body" || ["dnd5e_srd", "pf2e"].includes(system)) &&
      !items.some(({ gear }) => gear.slot === slot)
  )
  function send(event_type: string, payload: World) {
    const event_payload = { ...payload, actor_id: actor.id }
    write.save((key) => rpg.record(key, session, { event_type, event_payload }))
  }
  return (
    <section className={panel + " text-sm break-words"} aria-label="Inventory">
      <h3 className={heading}>Inventory</h3>
      {!actor ? (
        <p>Add a character sheet to manage gear.</p>
      ) : (
        <>
          <label className="block">
            Inventory for
            <select
              className={field}
              value={actor.id}
              onChange={(e) => select(e.target.value)}
              disabled={write.busy}
            >
              {actors.map((a) => (
                <option value={a.id} key={a.id}>
                  {a.name}
                </option>
              ))}
            </select>
          </label>
          {/* Discard drafts on a new snapshot. Keep unconfirmed writes above this boundary for exact retries. */}
          <fieldset
            className="min-w-0 space-y-2"
            disabled={write.busy}
            key={JSON.stringify([
              session.id,
              session.last_event_sequence,
              session.current_snapshot_version,
              actor.id
            ])}
          >
            {!items.length && <p>No items yet.</p>}
            {items.map(({ id, gear, name }) => (
              <Item
                key={id}
                item_id={id}
                name={name}
                gear={gear}
                actor={actor}
                actors={actors}
                free={free}
                send={readOnly ? undefined : send}
                rollUnder={session.custom_rules?.comparison === "at_most"}
              />
            ))}
            {!readOnly && <AddItem actor={actor} send={send} />}
          </fieldset>
        </>
      )}
      {!readOnly && write.issue}
    </section>
  )
}

function Item({
  item_id,
  name,
  gear,
  actor,
  actors,
  free,
  send,
  rollUnder
}: {
  item_id: string
  name: string
  gear: World
  actor: Holder
  actors: Holder[]
  free: [string, string][]
  send?: Send
  rollUnder: boolean
}) {
  const slot = label(gear.slot)
  const attribute = label(gear.attribute)
  const resource = label(gear.resource)
  const count = Number(gear.quantity ?? 1)
  const pool = actor.resources[resource]
  const bonus = (rollUnder ? "−" : "+") + label(gear.bonus)
  const summary = [
    count > 1 ? name + " ×" + count : name,
    slot && "Equipped · " + slot,
    attribute && attribute + " " + bonus + (slot ? "" : " when equipped"),
    resource &&
      "Restores " + label(gear.restore) + " " + resource.replaceAll("_", " ")
  ]
    .filter(Boolean)
    .join(" · ")
  if (!send) return <p>{summary}</p>

  const compatible = (a: Holder) =>
    (!attribute || Object.hasOwn(a.attributes, attribute)) &&
    (!resource || Object.hasOwn(a.resources, resource))
  const recipients = actors.filter((a) => a.id !== actor.id && compatible(a))

  return (
    <details className="space-y-2 rounded-lg border border-border p-3">
      <summary className="cursor-pointer font-medium">{summary}</summary>
      {slot ? (
        <Button
          size="sm"
          onClick={() => send("inventory.unequipped", { item_id })}
        >
          Unequip
        </Button>
      ) : !compatible(actor) ? (
        <p>The character sheet is missing {attribute || resource}.</p>
      ) : (
        <>
          {resource && record(pool) && (
            <div className="flex flex-wrap items-center gap-2">
              <Button
                size="sm"
                disabled={Number(pool.current) >= Number(pool.maximum)}
                onClick={() => send("inventory.consumed", { item_id })}
              >
                Consume one
              </Button>
              <span>
                {resource.replaceAll("_", " ")} · {label(pool.current)}/
                {label(pool.maximum)}
              </span>
            </div>
          )}
          {!resource && (
            <div className="flex flex-wrap gap-2">
              {count !== 1 ? (
                <p>Only single items can be equipped.</p>
              ) : !free.length ? (
                <p>Unequip an item to free a slot.</p>
              ) : (
                free.map(([slot, text]) => (
                  <Button
                    key={slot}
                    size="sm"
                    onClick={() =>
                      send("inventory.equipped", { item_id, slot })
                    }
                  >
                    {text}
                  </Button>
                ))
              )}
            </div>
          )}
          {recipients.length > 0 && (
            <form
              className="flex flex-wrap items-end gap-2"
              onSubmit={(e) => {
                e.preventDefault()
                const data = new FormData(e.currentTarget)
                const quantity = Number(data.get("quantity") ?? 1)
                send("inventory.transferred", {
                  item_id,
                  quantity,
                  to_actor_id: data.get("recipient"),
                  ...(quantity < count ? { new_item_id: newUuid() } : {})
                })
              }}
            >
              <label className="min-w-0 grow">
                Transfer to
                <select name="recipient" className={field} required>
                  <option value="">Choose a recipient</option>
                  {recipients.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.name}
                    </option>
                  ))}
                </select>
              </label>
              {count > 1 && (
                <label>
                  Transfer quantity
                  <Quantity max={count} />
                </label>
              )}
              <Button size="sm" type="submit" variant="outline">
                Transfer
              </Button>
            </form>
          )}
        </>
      )}
    </details>
  )
}

function Quantity({ max, name = "quantity" }: { max: number; name?: string }) {
  return (
    <input
      className={field}
      name={name}
      type="number"
      min={1}
      max={max}
      defaultValue={1}
      required
    />
  )
}

function AddItem({ actor, send }: { actor: Holder; send: Send }) {
  const effects = [
    ...Object.keys(actor.attributes).map((key) => ({
      key,
      bonus: true,
      text: "Bonus to " + key
    })),
    ...Object.keys(actor.resources).map((key) => ({
      key,
      bonus: false,
      text: "Restore " + key.replaceAll("_", " ")
    }))
  ]
  const [index, choose] = useState(-1)
  const effect = effects[index]
  return (
    <details className="space-y-2">
      <summary className="cursor-pointer font-medium">Add item</summary>
      <form
        className="space-y-2"
        onSubmit={(e) => {
          e.preventDefault()
          const data = new FormData(e.currentTarget)
          const name = String(data.get("name")).trim()
          const amount = Number(data.get("amount"))
          if (!name) return
          send("inventory.acquired", {
            item_id: newUuid(),
            name,
            quantity: Number(data.get("quantity")),
            ...(!effect
              ? {}
              : effect.bonus
                ? { attribute: effect.key, bonus: amount }
                : { resource: effect.key, restore: amount })
          })
        }}
      >
        <div className="grid grid-cols-[minmax(0,1fr)_6rem] gap-2">
          <label>
            Item name
            <input
              className={field}
              name="name"
              pattern=".*\S.*"
              maxLength={200}
              required
            />
          </label>
          <label>
            Quantity
            <Quantity max={9999} />
          </label>
        </div>
        <div className="grid grid-cols-[minmax(0,1fr)_6rem] gap-2">
          <label>
            Item effect
            <select
              className={field}
              value={index}
              onChange={(e) => choose(Number(e.target.value))}
            >
              <option value={-1}>None</option>
              {effects.map(({ text }, i) => (
                <option key={i} value={i}>
                  {text}
                </option>
              ))}
            </select>
          </label>
          {effect && (
            <label>
              Amount
              <Quantity
                key={index}
                name="amount"
                max={effect.bonus ? 3 : 100}
              />
            </label>
          )}
        </div>
        <Button type="submit" variant="outline">
          Save item
        </Button>
      </form>
    </details>
  )
}
