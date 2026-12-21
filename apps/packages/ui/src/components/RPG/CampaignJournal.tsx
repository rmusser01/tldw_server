import React, { useState } from "react"
import { z } from "zod"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import {
  ReadStatus,
  field,
  heading,
  panel,
  useRpgRead,
  useRpgWrite
} from "./workspace-data"
import { entities, label, type World } from "./solo-state"

const kinds = [
  "Fact",
  "Rumor",
  "Promise",
  "Threat",
  "Relationship",
  "Milestone"
] as const
const entry = z.object({
  entry_id: z.string(),
  kind: z.enum(kinds),
  text: z.string(),
  resolved: z.boolean(),
  publication: z.boolean().optional(),
  source_session_id: z.number().int().positive(),
  sequence_number: z.number().int().positive()
})
type Entry = z.infer<typeof entry>
export function reviewed(state: World) {
  return entities(state.journal)
    .flatMap(({ item }) => {
      const row = entry.safeParse(item)
      return row.success ? [row.data] : []
    })
    .sort(
      (a, b) =>
        b.source_session_id - a.source_session_id ||
        b.sequence_number - a.sequence_number
    )
}

function Source({ row }: { row: Entry }) {
  const [open, toggle] = useState(false)
  const { source_session_id: id, sequence_number: seq } = row
  const event = useRpgRead(
    ["journal-source", id, seq],
    (signal) => rpg.events(id, seq - 1, 1, signal),
    open
  )
  const source = event.data?.items[0]
  return (
    <>
      <button
        className="text-xs text-primary hover:underline"
        type="button"
        aria-expanded={open}
        onClick={() => toggle(!open)}
      >
        Session {id} · Event {seq}
      </button>
      {open && (
        <div className="rounded-lg bg-surface2 p-2 text-xs">
          <ReadStatus query={event} label="journal source" />
          {event.isSuccess &&
            (source?.sequence_number === seq &&
            source.event_type === "journal.upserted" ? (
              <p>Recorded by owner · {label(source.event_payload.text)}</p>
            ) : (
              "Source no longer available"
            ))}
        </div>
      )}
    </>
  )
}

export function CampaignJournal({
  state,
  session,
  readOnly
}: {
  state: World
  session: RpgSession
  readOnly: boolean
}) {
  const [query, search] = useState("")
  const [text, setText] = useState("")
  const [kind, setKind] = useState<Entry["kind"]>("Fact")
  const write = useRpgWrite({ preserveRetryOnRefresh: true })
  const matches = (s: string) =>
    s.toLowerCase().includes(query.trim().toLowerCase())
  const entries = reviewed(state).filter((e) => matches(e.kind + " " + e.text))
  const world = [
    ["npcs", "NPC"],
    ["quests", "Quest"],
    ["clocks", "Clock"],
    ["factions", "Faction"],
    ["locations", "Place"]
  ]
    .flatMap(([key, category]) =>
      entities(state[key]).map(({ id, item, name }) => ({
        id: key + id,
        text: [
          category,
          name,
          label(item.status),
          label(item.summary) || label(item.description),
          label(item.progress) || label(item.current),
          label(item.target) || label(item.maximum)
        ]
          .filter(Boolean)
          .join(" · ")
      }))
    )
    .filter((row) => matches(row.text))
  function save(
    data: Pick<
      Entry,
      "entry_id" | "kind" | "text" | "resolved" | "publication"
    >,
    clear?: () => void
  ) {
    write.save(
      (key) =>
        rpg.record(key, session, {
          event_type: "journal.upserted",
          event_payload: data
        }),
      clear
    )
  }
  return (
    <section
      aria-label="Campaign journal"
      tabIndex={-1}
      id="rpg-journal"
      className={panel + " text-sm"}
    >
      <h3 className={heading}>Campaign journal</h3>
      <p className="text-text-muted">
        Reviewed entries travel with a continued session and may be shared with
        the linked GM. Rumors remain unverified.
      </p>
      {session.pending_proposal_count > 0 && (
        <a className="text-primary" href="#rpg-log">
          Review pending changes separately
        </a>
      )}
      <label className="block">
        Search journal
        <input
          type="search"
          className={field}
          value={query}
          onChange={(e) => search(e.target.value)}
        />
      </label>
      <div className="max-h-80 space-y-2 overflow-auto break-words">
        {!entries.length && !world.length && (
          <p>{query ? "No matching entries" : "No journal entries yet"}</p>
        )}
        {entries.map((row) => (
          <article
            key={row.entry_id}
            className="space-y-1 border-b border-border pb-2"
          >
            <p>
              <strong>
                {row.kind}
                {row.resolved ? " · Resolved" : ""}
              </strong>{" "}
              · {row.text}
            </p>
            <Source row={row} />
            {row.kind === "Milestone" && (
              <div>
                <p className="text-xs text-text-muted">
                  {row.publication
                    ? "Approved for cards, exports and optional generation."
                    : "Excluded from cards and exports."}
                </p>
                {!readOnly && (
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={write.busy}
                    onClick={() =>
                      save({
                        entry_id: row.entry_id,
                        kind: row.kind,
                        text: row.text,
                        resolved: row.resolved,
                        publication: !row.publication
                      })
                    }
                  >
                    {row.publication
                      ? "Withdraw from cards and exports"
                      : "Allow cards and exports"}
                  </Button>
                )}
              </div>
            )}
            {!readOnly && (
              <Button
                size="sm"
                variant="ghost"
                disabled={write.busy}
                onClick={() =>
                  save({
                    entry_id: row.entry_id,
                    kind: row.kind,
                    text: row.text,
                    resolved: !row.resolved,
                    ...(row.publication ? { publication: true } : {})
                  })
                }
              >
                {row.resolved ? "Reopen" : "Resolve"}
              </Button>
            )}
          </article>
        ))}
        {world.map((row) => (
          <p key={row.id}>{row.text}</p>
        ))}
      </div>
      {!readOnly && (
        <form
          className="space-y-2"
          onSubmit={(e) => {
            e.preventDefault()
            if (text.trim())
              save(
                {
                  entry_id: newUuid(),
                  kind,
                  text: text.trim(),
                  resolved: false
                },
                () => {
                  setText("")
                  search("")
                }
              )
          }}
        >
          <label className="block">
            Entry type
            <select
              disabled={write.busy}
              className={field}
              value={kind}
              onChange={(e) => setKind(z.enum(kinds).parse(e.target.value))}
            >
              {kinds.map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
          <label className="block">
            Journal entry
            <textarea
              className={field}
              maxLength={1000}
              required
              disabled={write.busy}
              value={text}
              onChange={(e) => setText(e.target.value)}
            />
          </label>
          <Button type="submit" disabled={!text.trim() || write.busy}>
            Record entry
          </Button>
          {write.issue}
        </form>
      )}
    </section>
  )
}
