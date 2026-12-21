/** Current release permissions for keepsakes and editions. Never serialize raw state. */
import { z } from "zod"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"
import { entities, type World } from "./solo-state"

const positive = z.number().int().positive()
const scene = z.object({
  kind: z.literal("scene"),
  visibility: z.literal("table"),
  line: positive,
  index: z.number().int().nonnegative(),
  media_id: positive,
  revision: z.string().min(1).max(128),
  text: z.string().min(1).max(1500)
})
const milestone = z.object({
  kind: z.literal("Milestone"),
  entry_id: z.string().min(1).max(120),
  publication: z.literal(true),
  source_session_id: positive,
  sequence_number: positive,
  text: z.string().min(1).max(1000),
  resolved: z.boolean()
})

export type CardSource = {
  id: string
  kind: "Scene" | "Milestone"
  attribution: string
  text: string
}

export function cardSources(state: World): CardSource[] {
  const rows: CardSource[] = []
  for (const { id, item } of entities(state.adventure)) {
    const result = scene.safeParse(item)
    if (!result.success) continue
    const s = result.data
    if (id !== s.media_id + "-" + s.index || !s.text.trim()) continue
    rows.push({
      id: "scene-" + id,
      kind: "Scene",
      text: s.text,
      attribution: "Source " + s.media_id + " · line " + s.line
    })
  }
  for (const { id, item } of entities(state.journal)) {
    const result = milestone.safeParse(item)
    if (
      !result.success ||
      result.data.entry_id !== id ||
      !result.data.text.trim()
    )
      continue
    const m = result.data
    rows.push({
      id: "milestone-" + id,
      kind: "Milestone",
      text: m.text,
      attribution:
        "Session " + m.source_session_id + " · event " + m.sequence_number
    })
  }
  return rows
}

export async function assertCurrent(session: RpgSession, signal: AbortSignal) {
  signal.throwIfAborted()
  const account = getAuthConnectionRevision()
  const head = await rpg.session(session.id, signal)
  signal.throwIfAborted()
  if (
    account !== getAuthConnectionRevision() ||
    head.id !== session.id ||
    head.campaign_id !== session.campaign_id ||
    head.version !== session.version ||
    head.current_snapshot_version !== session.current_snapshot_version ||
    head.last_event_sequence !== session.last_event_sequence
  )
    throw new Error(
      "The session changed. Refresh and review the selection again."
    )
}
