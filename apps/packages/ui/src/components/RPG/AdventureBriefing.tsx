import React, { useState } from "react"
import type { RpgLogEntry, RpgSession } from "@/services/tldw/rpg"
import {
  active,
  condition,
  entities,
  label,
  latest,
  type World
} from "./solo-state"
import { reviewed } from "./CampaignJournal"
import { record } from "./Roll"
import { panel, useEventWindow } from "./workspace-data"

function describe({ event_payload: data, event_type: type }: RpgLogEntry) {
  if (type === "table.message") return ""
  if (type === "roll.recorded" && record(data.result)) {
    const result = data.result
    const roll = record(result.roll) ? result.roll : result
    return [
      label(result.check_label) || label(roll.expression),
      label(roll.total),
      label(result.answer)
    ]
      .filter(Boolean)
      .join(" · ")
  }
  return (
    label(data.text) ||
    label(data.summary) ||
    label(data.title) ||
    label(data.name) ||
    type.replaceAll(".", " ")
  )
}

export function AdventureBriefing({
  state,
  session,
  stale = false
}: {
  state: World
  session: RpgSession
  stale?: boolean
}) {
  const end = session.last_event_sequence
  const [expanded, toggle] = useState(true)
  const events = useEventWindow(session.id, end, expanded && !stale)
  const party = entities(state.actors).map((a) =>
    [a.name, condition(a.item)].filter(Boolean).join(" · ")
  )
  const objectives = active(state.quests).map((q) => q.name)
  const obligations = reviewed(state)
    .filter((e) => !e.resolved && ["Promise", "Threat"].includes(e.kind))
    .map((e) => e.kind + " · " + e.text)
  const scene = record(state.scene)
    ? label(state.scene.title) || label(state.scene.summary)
    : ""
  const recap = latest(state.memory)
  if (
    stale ||
    (!end &&
      !scene &&
      !recap &&
      !party.length &&
      !objectives.length &&
      !obligations.length)
  )
    return null
  const recent = events.data?.items
    .slice()
    .reverse()
    .filter(
      (row) =>
        row.sequence_number <= end &&
        row.event_type !== "table.message" &&
        !(
          row.event_type === "calendar.scheduled" &&
          row.event_payload.known === false
        )
    )
    .slice(0, 3)
  return (
    <section
      className={panel + " break-words text-sm"}
      aria-label="Adventure briefing"
    >
      <button
        type="button"
        aria-expanded={expanded}
        onClick={() => toggle(!expanded)}
        className="flex w-full justify-between font-semibold"
      >
        Resume adventure <span aria-hidden>{expanded ? "−" : "+"}</span>
      </button>
      {expanded && (
        <>
          {scene && <p>Scene · {scene}</p>}
          {party.length > 0 && <p>Party · {party.join(", ")}</p>}
          {objectives.length > 0 && <p>Next · {objectives.join(" · ")}</p>}
          {obligations.map((item, i) => (
            <p key={i}>{item}</p>
          ))}
          {recap && <p className="whitespace-pre-wrap">Last recap · {recap}</p>}
          {recent?.map((row) => (
            <p
              key={row.sequence_number}
              className="line-clamp-2 text-text-muted"
            >
              #{row.sequence_number} · {describe(row)}
            </p>
          ))}
          <div className="flex flex-wrap gap-4 font-medium text-primary">
            <a
              href={session.linked_chat_id ? "#rpg-play" : "#rpg-log"}
              onClick={() => toggle(false)}
            >
              Continue playing
            </a>
            <a href="#rpg-journal">Review journal</a>
          </div>
        </>
      )}
    </section>
  )
}
