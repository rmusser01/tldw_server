import React, { useEffect, useRef, useState } from "react"
import { z } from "zod"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import { field, panel, useRpgWrite } from "./workspace-data"

const accepted = z.object({
  recap_id: z.string(),
  source_session_id: z.number().int(),
  start: z.number().int(),
  end: z.number().int(),
  text: z.string()
})
type Draft = Awaited<ReturnType<typeof rpg.recap>>

export function CampaignRecap({
  session,
  memory,
  readOnly
}: {
  session: RpgSession
  memory: unknown
  readOnly: boolean
}) {
  const recaps = Array.isArray(memory)
    ? memory.flatMap((item) => {
        const parsed = accepted.safeParse(item)
        return parsed.success ? [parsed.data] : []
      })
    : []
  return (
    <details className={panel + " text-sm"}>
      <summary className="cursor-pointer font-semibold text-text">
        Campaign memory ({recaps.length})
      </summary>
      {recaps.length === 0 && (
        <p className="text-text-muted">No accepted recaps yet.</p>
      )}
      {recaps.map((entry) => (
        <div key={entry.recap_id}>
          <p className="text-xs text-text-muted">
            Session {entry.source_session_id} · Events {entry.start}–{entry.end}
          </p>
          <p className="whitespace-pre-wrap break-words">{entry.text}</p>
        </div>
      ))}
      {!readOnly &&
        (session.last_event_sequence > 0 ? (
          <RecapEditor key={session.id} session={session} />
        ) : (
          <p className="text-text-muted">
            Add a journal entry to generate a recap.
          </p>
        ))}
    </details>
  )
}

function RecapEditor({ session }: { session: RpgSession }) {
  const latest = session.last_event_sequence
  const [first, setFirst] = useState<string>()
  const [last, setLast] = useState<string>()
  const [draft, setDraft] = useState<Draft>()
  const [generating, setGenerating] = useState(false)
  const [failed, setFailed] = useState(false)
  const transport = useRef<AbortController | null>(null)
  useEffect(() => () => transport.current?.abort(), [])
  const write = useRpgWrite()
  const start = Number(first ?? draft?.start ?? Math.max(1, latest - 99))
  const end = Number(last ?? draft?.end ?? latest)
  const valid =
    Number.isInteger(start) &&
    Number.isInteger(end) &&
    start >= 1 &&
    start <= end &&
    end <= latest &&
    end - start < 100
  const stale =
    draft &&
    (draft.base_event_sequence !== latest ||
      draft.start !== start ||
      draft.end !== end)
  const busy = generating || write.busy

  const canAccept =
    draft &&
    !stale &&
    valid &&
    !busy &&
    draft.text.trim() !== "" &&
    draft.text.length <= 2400

  async function generate() {
    const controller = new AbortController()
    transport.current = controller
    setGenerating(true)
    setFailed(false)
    write.clearError()
    try {
      const result = await rpg.recap(session.id, start, end, controller.signal)
      if (
        result.source_session_id !== session.id ||
        result.start !== start ||
        result.end !== end
      ) {
        throw new Error("Unexpected recap source")
      }
      if (!controller.signal.aborted) setDraft(result)
    } catch {
      if (!controller.signal.aborted) setFailed(true)
    } finally {
      if (!controller.signal.aborted) setGenerating(false)
    }
  }

  function accept() {
    if (!canAccept) return
    const event_payload = {
      recap_id: newUuid(),
      source_session_id: session.id,
      start,
      end,
      text: draft.text.trim()
    }
    write.save(
      (key) =>
        rpg.record(key, session, {
          event_type: "recap.accepted",
          event_payload
        }),
      () => {
        setDraft(undefined)
        setFailed(false)
      }
    )
  }

  return (
    <div className="space-y-2 border-t border-border pt-3">
      <p className="text-text-muted">
        Choose up to 100 events from 1 to {latest}, including both ends.
      </p>
      <div className="grid grid-cols-2 gap-2">
        <label>
          First event
          <input
            className={field}
            type="number"
            min={1}
            max={latest}
            disabled={busy}
            value={first ?? start}
            onChange={(e) => setFirst(e.target.value)}
          />
        </label>
        <label>
          Last event
          <input
            className={field}
            type="number"
            min={1}
            max={latest}
            disabled={busy}
            value={last ?? end}
            onChange={(e) => setLast(e.target.value)}
          />
        </label>
      </div>
      {draft && (
        <>
          <label className="block">
            Recap draft
            <textarea
              className={field}
              rows={5}
              maxLength={2400}
              value={draft.text}
              disabled={busy}
              onChange={(e) => setDraft({ ...draft, text: e.target.value })}
            />
          </label>
          {stale && (
            <p role="alert">
              The session or range changed. Regenerate the recap before
              accepting.
            </p>
          )}
        </>
      )}
      {failed && <p role="alert">Could not generate the recap. Try again.</p>}
      {write.issue}
      <div className="flex flex-wrap gap-2">
        <Button
          size="sm"
          variant="outline"
          loading={generating}
          disabled={busy || !valid}
          onClick={generate}
        >
          {draft ? "Regenerate recap" : "Generate recap"}
        </Button>
        {draft && (
          <Button size="sm" disabled={!canAccept} onClick={accept}>
            Accept recap
          </Button>
        )}
      </div>
    </div>
  )
}
