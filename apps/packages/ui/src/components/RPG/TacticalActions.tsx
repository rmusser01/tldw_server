import React, { useState } from "react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { entities, label, condition, type World } from "./solo-state"
import { Roll, record } from "./Roll"
import { field, heading, panel, useRpgWrite } from "./workspace-data"

export function TacticalActions({
  session,
  state,
  readOnly
}: {
  session: RpgSession
  state: World
  readOnly: boolean
}) {
  const write = useRpgWrite({ preserveRetryOnRefresh: true })
  const [target, select] = useState("")
  const [ability, pick] = useState("")
  const [receipt, show] = useState<World>()
  const fight = state.encounter
  if (
    !record(fight) ||
    !fight.active ||
    !record(state.board) ||
    !Array.isArray(state.board.tokens)
  )
    return null
  const actors = entities(state.actors)
  const current = actors.find((a) => a.id === fight.current)
  const tokens = state.board.tokens.filter(record)
  const position = tokens.find((t) => t.actor_id === fight.current)
  if (!current || !position)
    return (
      <p>Place the current combatant on the board to use tactical actions.</p>
    )
  const sheet = current.item.sheet
  const attributes =
    record(sheet) && record(sheet.attributes)
      ? Object.keys(sheet.attributes)
      : []
  const attribute = attributes.includes(ability) ? ability : attributes[0]
  const targets = actors.filter(
    (a) =>
      a.id !== current.id &&
      Array.isArray(fight.order) &&
      fight.order.includes(a.id) &&
      !(Array.isArray(fight.unavailable) && fight.unavailable.includes(a.id)) &&
      tokens.some((t) => t.actor_id === a.id)
  )
  const target_id = targets.some((t) => t.id === target) ? target : ""
  const fightActor = current.id
  function submit(command: World) {
    write.save(
      (key) => rpg.combat(key, session, { ...command, actor_id: fightActor }),
      (response) => {
        show(response)
        select("")
        pick("")
      }
    )
  }
  return (
    <section
      className={panel + " text-sm space-y-2"}
      aria-label="Tactical actions"
    >
      <h3 className={heading}>Tactical actions · {current.name}</h3>
      <p>{condition(current.item)}</p>
      <p>
        Direct either side. Each action ends the turn and locks free movement
        for this encounter. A hit costs one point of HP, Fate or custom points.
      </p>
      <fieldset
        className="space-y-2"
        disabled={readOnly || write.busy || !attribute}
      >
        <div className="flex flex-wrap gap-2">
          {(
            [
              ["North", 0, -1],
              ["East", 1, 0],
              ["South", 0, 1],
              ["West", -1, 0]
            ] as const
          ).map(([name, dx, dy]) => {
            const x = Number(position.x) + dx,
              y = Number(position.y) + dy
            const terrain =
              record(state.board) && Array.isArray(state.board.terrain)
                ? state.board.terrain
                : []
            return (
              <Button
                key={name}
                disabled={
                  !terrain[y]?.[x] ||
                  terrain[y][x] === "#" ||
                  tokens.some((t) => t.x === x && t.y === y)
                }
                onClick={() => submit({ action: "move", x, y })}
              >
                Move {name.toLowerCase()}
              </Button>
            )
          })}
        </div>
        <label>
          Attack attribute
          <select
            className={field}
            value={attribute ?? ""}
            onChange={(e) => pick(e.target.value)}
          >
            {attributes.map((a) => (
              <option key={a}>{a}</option>
            ))}
          </select>
        </label>
        <label>
          Target
          <select
            className={field}
            value={target_id}
            onChange={(e) => select(e.target.value)}
          >
            <option value="">Choose a combatant</option>
            {targets.map((t) => (
              <option key={t.id} value={t.id}>
                {t.name} · {condition(t.item)}
              </option>
            ))}
          </select>
        </label>
        <p>
          Strike an adjacent cell or shoot up to four cells in a straight line.
          Every shot spends one ammo.
        </p>
        <Button
          disabled={!target_id}
          onClick={() => submit({ action: "strike", target_id, attribute })}
        >
          Strike
        </Button>
        <Button
          disabled={!target_id}
          onClick={() => submit({ action: "shot", target_id, attribute })}
        >
          Shoot
        </Button>
      </fieldset>
      {!attribute && (
        <p>Add a sheet and attributes to the current actor first.</p>
      )}
      {receipt && (
        <div role="status">
          {label(receipt.actor_id)} · {label(receipt.action)}{" "}
          {label(receipt.target_id)}
          {record(receipt.result) && <Roll result={receipt.result} />}
        </div>
      )}
      {write.issue}
    </section>
  )
}
