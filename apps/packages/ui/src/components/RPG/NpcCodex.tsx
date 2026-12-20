import React, { createContext, useContext, useMemo, useState } from "react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import { entities, label, type World } from "./solo-state"
import { record } from "./Roll"
import { field, heading, panel, useRpgWrite } from "./workspace-data"

const disclosed = (rows: unknown) =>
  entities(rows).filter(
    ({ item }) => item.discovered === undefined || item.discovered === true
  )
const Directory = createContext<{
  people: ReturnType<typeof disclosed>
  person: string
  faction: string
  focus: (id: string, group?: string) => void
} | null>(null)

export function ContactBook({
  state,
  children
}: {
  state: World
  children: React.ReactNode
}) {
  const [person, select] = useState("")
  const [faction, group] = useState("")
  const people = useMemo(() => disclosed(state.npcs), [state.npcs])
  return (
    <Directory.Provider
      value={{
        people,
        person,
        faction,
        focus: (id, groupId = "") => {
          select(id)
          group(groupId)
        }
      }}
    >
      {children}
    </Directory.Provider>
  )
}

/** Match words, never fragments of another name or an ambiguous short name. */
export function ContactNames({ text }: { text: string }) {
  const book = useContext(Directory)
  if (!book?.people.length) return <>{text}</>
  const names = new Map<string, string | null>()
  for (const { name, id } of book.people) {
    const alias = name.split(",")[0].trim().toLowerCase()
    if (alias) names.set(alias, names.has(alias) ? null : id)
  }
  const parts = text.split(/([^\p{L}\p{M}\p{N}'’-]+)/u)
  const longest = Math.max(
    1,
    ...Array.from(names.keys(), (key) => key.split(/\s+/).length)
  )
  const nodes: React.ReactNode[] = []
  for (let i = 0; i < parts.length; i++) {
    let end = Math.min(parts.length, i + 2 * longest - 1)
    for (; end > i; end -= 2) {
      const phrase = parts.slice(i, end).join("")
      const id = names.get(phrase.toLowerCase())
      if (!id) continue
      nodes.push(
        <a
          className="font-medium text-primary underline"
          key={i}
          href="#rpg-contacts"
          onClick={() => book.focus(id)}
        >
          {phrase}
        </a>
      )
      i = end - 1
      break
    }
    if (end <= i) nodes.push(parts[i])
  }
  return <>{nodes}</>
}

const kinds = ["Ally", "Rival", "Owes"]
type Props = { state: World; session: RpgSession; readOnly: boolean }
export function NpcCodex({ state, session, readOnly }: Props) {
  const book = useContext(Directory)!
  const { people, focus, faction, person } = book
  const groups = disclosed(state.factions)
  const selected = people.filter(
    ({ id, item }) =>
      (!person || id === person) && (!faction || item.faction_id === faction)
  )
  const ids = new Set(selected.map((row) => row.id))
  const indexed = new Map(people.map((row) => [row.id, row]))
  const edges = people.flatMap((from) =>
    (Array.isArray(from.item.ties) ? from.item.ties : []).flatMap((tie) => {
      if (
        !record(tie) ||
        tie.known !== true ||
        !kinds.includes(label(tie.kind))
      )
        return []
      const to = indexed.get(label(tie.target))
      return to && (ids.has(from.id) || ids.has(to.id))
        ? [{ from, to, kind: label(tie.kind) }]
        : []
    })
  )
  const options = people.map((p) => (
    <option key={p.id} value={p.id}>
      {p.name}
    </option>
  ))
  const affiliations = groups.map((g) => (
    <option key={g.id} value={g.id}>
      {g.name}
    </option>
  ))
  const [from, setFrom] = useState("")
  const [to, setTo] = useState("")
  const [kind, setKind] = useState("Ally")
  const [name, setName] = useState("")
  const [summary, setSummary] = useState("")
  const [group, setGroup] = useState("")
  const write = useRpgWrite({ preserveRetryOnRefresh: true })
  const [allegiance, setAllegiance] = useState("")
  const source = indexed.get(from)
  const ties = Array.isArray(source?.item.ties) ? source.item.ties : []
  const duplicate = ties.some(
    (t) => record(t) && t.target === to && t.kind === kind && t.known === true
  )
  function save(data: World, done: () => void) {
    write.save(
      (key) =>
        rpg.record(key, session, {
          event_type: "npc.upserted",
          event_payload: data
        }),
      done
    )
  }
  return (
    <section
      className={panel + " text-sm break-words"}
      id="rpg-contacts"
      tabIndex={-1}
      aria-label="NPC codex"
    >
      <h3 className={heading}>NPC codex</h3>
      <div className="grid gap-2 sm:grid-cols-2">
        <label>
          Filter by person
          <select
            className={field}
            value={person}
            onChange={(e) => focus(e.target.value)}
          >
            <option value="">All contacts</option>
            {options}
          </select>
        </label>
        <label>
          Filter by faction
          <select
            className={field}
            value={faction}
            onChange={(e) => focus("", e.target.value)}
          >
            <option value="">All factions</option>
            {affiliations}
          </select>
        </label>
      </div>
      {selected.map((p) => (
        <article key={p.id} className="rounded-lg bg-surface2 p-3">
          <strong>{p.name}</strong>{" "}
          {groups.find((g) => g.id === p.item.faction_id)?.name}
          <p>{label(p.item.summary) || label(p.item.description)}</p>
        </article>
      ))}
      {!selected.length && <p>No known contacts here.</p>}
      <ul aria-label="Known relationships">
        {edges.map(({ from, to, kind }, i) => (
          <li className="flex flex-wrap items-center gap-2 py-1" key={i}>
            <button
              className="font-medium text-primary"
              onClick={() => focus(from.id)}
            >
              {from.name}
            </button>
            <span aria-hidden>→</span>
            <span>{kind}</span>
            <span aria-hidden>→</span>
            <button
              className="font-medium text-primary"
              onClick={() => focus(to.id)}
            >
              {to.name}
            </button>
          </li>
        ))}
      </ul>
      {!readOnly && (
        <details>
          <summary className="cursor-pointer font-medium">
            Manage contacts
          </summary>
          <fieldset
            className="grid min-w-0 gap-2 pt-2 sm:grid-cols-2"
            disabled={write.busy}
          >
            <label>
              Contact name
              <input
                className={field}
                value={name}
                maxLength={120}
                onChange={(e) => setName(e.target.value)}
              />
            </label>
            <label>
              Allegiance
              <select
                className={field}
                value={group}
                onChange={(e) => setGroup(e.target.value)}
              >
                <option value="">Unaffiliated</option>
                {affiliations}
              </select>
            </label>
            <label>
              Known facts
              <input
                className={field}
                value={summary}
                maxLength={500}
                onChange={(e) => setSummary(e.target.value)}
              />
            </label>
            <Button
              disabled={!name.trim()}
              onClick={() => {
                const npc_id = newUuid()
                save(
                  {
                    npc_id,
                    name: name.trim(),
                    summary: summary.trim(),
                    faction_id: group
                  },
                  () => {
                    setName("")
                    setSummary("")
                    focus(npc_id)
                  }
                )
              }}
            >
              Add contact
            </Button>
            <label>
              From contact
              <select
                value={from}
                className={field}
                onChange={(e) => {
                  setFrom(e.target.value)
                  setAllegiance(
                    label(indexed.get(e.target.value)?.item.faction_id)
                  )
                }}
              >
                <option value="">Choose person</option>
                {options}
              </select>
            </label>
            <label>
              New allegiance
              <select
                className={field}
                disabled={!source}
                value={allegiance}
                onChange={(e) => setAllegiance(e.target.value)}
              >
                <option value="">Unaffiliated</option>
                {affiliations}
              </select>
            </label>
            <Button
              disabled={!source || label(source.item.faction_id) === allegiance}
              onClick={() =>
                save({ npc_id: from, faction_id: allegiance }, () =>
                  focus(from)
                )
              }
            >
              Update allegiance
            </Button>
            <label>
              Related contact
              <select
                value={to}
                className={field}
                onChange={(e) => setTo(e.target.value)}
              >
                <option value="">Choose person</option>
                {options}
              </select>
            </label>
            <label>
              Relationship
              <select
                className={field}
                value={kind}
                onChange={(e) => setKind(e.target.value)}
              >
                {kinds.map((k) => (
                  <option key={k}>{k}</option>
                ))}
              </select>
            </label>
            <Button
              disabled={!source || !indexed.has(to) || from === to || duplicate}
              onClick={() =>
                save(
                  {
                    npc_id: from,
                    ties: [...ties, { target: to, kind, known: true }]
                  },
                  () => {
                    setTo("")
                    focus(from)
                  }
                )
              }
            >
              Record relationship
            </Button>
          </fieldset>
          {write.issue}
        </details>
      )}
    </section>
  )
}
