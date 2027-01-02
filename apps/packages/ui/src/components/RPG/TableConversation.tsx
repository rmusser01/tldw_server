import React, { useEffect, useRef, useState } from "react"
import { Crown, MessageCircle, UserRound } from "lucide-react"
import { Button } from "@/components/Common/Button"
import { rpg, type PartyView, type RpgSession } from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import { record } from "./Roll"
import { field, heading, panel, useRpgWrite } from "./workspace-data"

type TableMessage = PartyView["messages"][number]

function isMessage(item: unknown): item is TableMessage {
  return (
    record(item) &&
    typeof item.message_id === "string" &&
    typeof item.actor_id === "string" &&
    typeof item.text === "string"
  )
}

export function HostConversation({
  session,
  state,
  readOnly,
  stale
}: {
  session: RpgSession
  state: Record<string, unknown>
  readOnly: boolean
  stale: boolean
}) {
  const messages = Array.isArray(state.table_messages)
    ? state.table_messages.filter(isMessage)
    : []
  const actors = record(state.actors) ? state.actors : {}
  const nameOf = (id: string) => {
    const actor = actors[id]
    return record(actor) && typeof actor.name === "string" ? actor.name : id
  }
  return (
    <TableConversation messages={messages} nameOf={nameOf}>
      {!readOnly && (
        <fieldset className="min-w-0" disabled={stale}>
          <PublicMessage
            sceneTitle={
              record(state.scene) && typeof state.scene.title === "string"
                ? state.scene.title.trim()
                : undefined
            }
            prepare={(text) => {
              const event_payload = {
                message_id: newUuid(),
                actor_id: "GM",
                text
              }
              return (key) =>
                rpg.record(key, session, {
                  event_type: "table.message",
                  event_payload
                })
            }}
          />
        </fieldset>
      )}
    </TableConversation>
  )
}

export function TableConversation({
  messages,
  nameOf,
  children
}: {
  messages: TableMessage[]
  nameOf: (id: string) => string
  children: React.ReactNode
}) {
  const log = useRef<HTMLOListElement>(null)
  const follow = useRef(true)
  const last = messages.at(-1)?.message_id
  useEffect(() => {
    const el = log.current
    if (el && follow.current) el.scrollTop = el.scrollHeight
  }, [last])
  return (
    <section className={panel}>
      <h3 className={heading}>
        <MessageCircle size={17} aria-hidden />
        Table chat
      </h3>
      <ol
        ref={log}
        aria-label="Table messages"
        aria-live="polite"
        tabIndex={0}
        onScroll={(e) => {
          const el = e.currentTarget
          follow.current = el.scrollHeight - el.clientHeight - el.scrollTop < 48
        }}
        className="max-h-96 space-y-5 overflow-y-auto py-1"
      >
        {messages.map((message) => {
          const gm = message.actor_id === "GM"
          const Icon = gm ? Crown : UserRound
          return (
            <li key={message.message_id} className="flex gap-3">
              <span
                className={
                  gm
                    ? "grid size-8 shrink-0 place-items-center rounded-full bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    : "grid size-8 shrink-0 place-items-center rounded-full bg-primary/10 text-primary"
                }
              >
                <Icon size={16} aria-hidden />
              </span>
              <div className="min-w-0">
                <strong
                  className={
                    gm ? "text-amber-700 dark:text-amber-300" : "text-primary"
                  }
                >
                  {gm ? "Game Master" : nameOf(message.actor_id)}
                </strong>
                <p className="mt-1 whitespace-pre-wrap leading-relaxed">
                  {message.text}
                </p>
              </div>
            </li>
          )
        })}
      </ol>
      {!messages.length && (
        <p className="text-text-muted">No public messages yet.</p>
      )}
      {children}
    </section>
  )
}

export function PublicMessage({
  actors,
  sceneTitle,
  prepare
}: {
  sceneTitle?: string
  actors?: { id: string; name: string }[]
  prepare: (text: string, actor: string) => (key: string) => Promise<unknown>
}) {
  const [actor, setActor] = useState(actors?.[0]?.id ?? "GM")
  const [text, setText] = useState("")
  const write = useRpgWrite()
  const valid =
    text.trim().length > 0 &&
    text.length <= 1000 &&
    (!actors || actors.some((item) => item.id === actor))
  return (
    <>
      <fieldset
        className="min-w-0 space-y-2 border-t border-border pt-3"
        disabled={write.busy}
      >
        {actors && (
          <label className="block">
            Act as
            <select
              className={field}
              value={actor}
              onChange={(e) => {
                setActor(e.target.value)
                setText("")
                write.clearError()
              }}
            >
              {actors.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name}
                </option>
              ))}
            </select>
          </label>
        )}
        <label className="block">
          {actors ? "Public action" : "Public message"}
          <textarea
            className={field}
            rows={2}
            maxLength={1000}
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        </label>
        <div className="flex flex-wrap items-center justify-between gap-2">
          {sceneTitle && sceneTitle.length <= 1000 && (
            <Button
              size="sm"
              variant="ghost"
              disabled={!!text}
              onClick={() => setText(sceneTitle)}
            >
              Insert scene title
            </Button>
          )}
          <Button
            variant="primary"
            size="sm"
            disabled={!valid}
            onClick={() =>
              write.save(prepare(text.trim(), actor), () => setText(""))
            }
          >
            {actors ? "Send action" : "Send message"}
          </Button>
        </div>
      </fieldset>
      {write.issue}
    </>
  )
}
