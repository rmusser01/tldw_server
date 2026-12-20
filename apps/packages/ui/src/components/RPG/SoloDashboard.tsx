import React, { useState } from "react"
import { ContactNames } from "./NpcCodex"
import { record } from "./Roll"
import {
  active,
  entities,
  label,
  condition,
  latest,
  type World
} from "./solo-state"
import { panel, field } from "./workspace-data"

export function SoloDashboard({
  state,
  readOnly
}: {
  state: World
  readOnly: boolean
}) {
  const [selection, select] = useState("hero")
  const actors = entities(state.actors)
  const hero = actors.find((a) => a.id === selection) ?? actors[0]
  const gear = entities(state.inventory).filter(
    ({ item }) =>
      (!item.actor_id || item.actor_id === hero?.id) && item.quantity !== 0
  )
  const quests = active(state.quests)
  const summary = record(state.scene) ? label(state.scene.summary) : ""
  const recent = latest(state.notes) || latest(state.memory)
  return (
    <section
      className={panel + " break-words text-sm"}
      aria-label="Adventure dashboard"
    >
      {summary && (
        <p className="text-base leading-relaxed">
          <ContactNames text={summary} />
        </p>
      )}
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="min-w-0 space-y-1">
          {actors.length > 1 ? (
            <label>
              Active hero
              <select
                className={field}
                value={hero.id}
                onChange={(e) => select(e.target.value)}
              >
                {actors.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.name}
                  </option>
                ))}
              </select>
            </label>
          ) : (
            <strong>{hero?.name ?? "No hero yet"}</strong>
          )}
          {hero && (
            <p className="font-medium tabular-nums text-primary">
              {condition(hero.item)}
            </p>
          )}
          <p>
            <strong>Gear</strong> ·{" "}
            {gear
              .map(
                ({ item, name }) =>
                  name +
                  (typeof item.quantity === "number" && item.quantity > 1
                    ? " ×" + item.quantity
                    : "")
              )
              .join(", ") || "None"}
          </p>
        </div>
        <div className="min-w-0">
          <strong>Current objectives</strong>
          {quests.length ? (
            <ul className="list-disc pl-4">
              {quests.map((q) => (
                <li key={q.id}>{q.name}</li>
              ))}
            </ul>
          ) : (
            <p>No active quests</p>
          )}
        </div>
      </div>
      {recent && (
        <p className="line-clamp-3 text-text-muted">
          Latest note or recap · {recent}
        </p>
      )}
      <nav
        aria-label="Adventure actions"
        className="flex flex-wrap gap-x-4 gap-y-2 border-t border-border pt-2 font-medium text-primary"
      >
        <a href="#rpg-play">Play</a>
        <a href="#rpg-sheets">Party</a>
        {!readOnly && <a href="#rpg-dice">Dice</a>}
        {!readOnly && <a href="#rpg-oracle">Oracle</a>}
        <a href="#rpg-calendar">Calendar</a>
        <a href="#rpg-objectives">Objectives</a>
        <a href="#rpg-contacts">People</a>
        <a href="#rpg-journal">Journal</a>
        <a href="#rpg-log">Session log</a>
      </nav>
    </section>
  )
}
