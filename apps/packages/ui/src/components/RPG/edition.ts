/** Build owner editions from confirmed releases. Never serialize event payloads or raw snapshots. */
import { loadServicePromptSnapshot } from "@/services/service-prompts"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import {
  concatenateAudioChapters,
  type ChapterAudio
} from "@/utils/audio-concat"
import { record } from "./Roll"
import { assertCurrent, cardSources, type CardSource } from "./publication"
import { entities, type World } from "./solo-state"

export type EditionRow = Omit<CardSource, "id"> & { sequence: number }
export type EditionFormat = "journal" | "book" | "archive" | "audio"

export async function previewEdition(
  session: RpgSession,
  state: World,
  start: number,
  end: number,
  signal: AbortSignal
) {
  if (
    !Number.isSafeInteger(start) ||
    !Number.isSafeInteger(end) ||
    start < 1 ||
    end < start ||
    end > session.last_event_sequence
  )
    throw new Error("Select a valid event range.")
  await assertCurrent(session, signal)
  const waiting = new Map(cardSources(state).map((row) => [row.id, row]))
  const rows: EditionRow[] = []
  const journal = record(state.journal) ? state.journal : {}
  const scenes = record(state.adventure) ? state.adventure : {}
  // Work back from the head, including releases after the requested end. A
  // newer disclosure must not accidentally publish text in an earlier range.
  let cursor = session.last_event_sequence
  while (cursor >= start && waiting.size) {
    const after = Math.max(start - 1, cursor - 100)
    const page = await rpg.events(session.id, after, cursor - after, signal)
    signal.throwIfAborted()
    if (
      page.items.length !== cursor - after ||
      page.items.some(
        (item, index) => item.sequence_number !== after + index + 1
      )
    )
      throw new Error("History is incomplete. Refresh before exporting.")
    for (const event of [...page.items].reverse()) {
      if (event.source_type !== "user") continue
      const sequence = event.sequence_number
      const data = event.event_payload
      function include(id: string) {
        const release = waiting.get(id)
        waiting.delete(id)
        if (release && sequence <= end)
          rows.push({
            sequence,
            kind: release.kind,
            text: release.text,
            attribution: release.attribution
          })
      }
      if (
        event.event_type === "journal.upserted" &&
        typeof data.entry_id === "string"
      ) {
        const row = journal[data.entry_id]
        if (
          record(row) &&
          row.source_session_id === session.id &&
          row.sequence_number === sequence &&
          data.kind === "Milestone" &&
          data.publication === true &&
          row.text === data.text
        )
          include("milestone-" + data.entry_id)
      } else if (
        event.event_type === "adventure.visibility" &&
        typeof data.section_id === "string"
      ) {
        if (data.visibility === "table") include("scene-" + data.section_id)
        else waiting.delete("scene-" + data.section_id)
      } else if (event.event_type === "adventure.published") {
        // Stored object keys sort lexically. Walk backwards in numeric source order.
        const sections = entities(data.sections).sort(
          (a, b) => Number(b.item.index) - Number(a.item.index)
        )
        for (const { id, item } of sections) {
          const row = scenes[id]
          if (
            record(row) &&
            row.revision === item.revision &&
            row.text === item.text &&
            item.visibility === "table" &&
            row.line === item.line &&
            item.kind === "scene"
          )
            include("scene-" + id)
          else waiting.delete("scene-" + id)
        }
      }
    }
    cursor = after
  }
  await assertCurrent(session, signal)
  return rows.reverse()
}

function chapter(row: EditionRow, index: number) {
  return "Chapter " + (index + 1) + ". " + row.kind + ".\n\n" + row.text
}

export function renderEdition(rows: EditionRow[], format: EditionFormat) {
  if (format === "archive")
    return JSON.stringify({ version: 1, entries: rows }, null, 2)
  return rows
    .map((row, index) => {
      const source = "Event " + row.sequence + " · " + row.attribution
      if (format === "audio") return chapter(row, index)
      if (format === "book") return chapter(row, index) + "\n\n" + source
      return source + " · " + row.kind + "\n" + row.text
    })
    .join("\n\n")
}

export async function narrateEdition(
  session: RpgSession,
  rows: EditionRow[],
  settings: {
    model: string
    voice: string
    reserve?: import("./generation").Reserve
  },
  cancel: AbortSignal
) {
  if (!rows.length || !settings.model.trim())
    throw new Error("Select an edition and speech model.")
  const scope = await loadServicePromptSnapshot([], { signal: cancel })
  try {
    const signal = AbortSignal.any([cancel, scope.scopeSignal])
    const chapters: ChapterAudio[] = []
    let size = 0
    for (const [i, row] of rows.entries()) {
      await assertCurrent(session, signal)
      if (settings.reserve) {
        await settings.reserve("voice", settings.model.trim(), signal)
        await assertCurrent(session, signal)
      }
      signal.throwIfAborted()
      const buffer = await tldwClient.synthesizeSpeech(chapter(row, i), {
        model: settings.model.trim(),
        voice: settings.voice.trim() || undefined,
        signal,
        responseFormat: "wav",
        stream: false,
        requestScope: scope.requestScope
      })
      signal.throwIfAborted()
      size += buffer.byteLength
      if (!buffer.byteLength || size > 64 * 1024 * 1024)
        throw new Error("Audio is empty or too large. Try a smaller range.")
      chapters.push({
        id: String(i),
        title: row.attribution,
        blob: new Blob([buffer], { type: "audio/wav" })
      })
    }
    await assertCurrent(session, signal)
    const { blob } = await concatenateAudioChapters(chapters, () =>
      signal.throwIfAborted()
    )
    await assertCurrent(session, signal)
    return blob
  } finally {
    scope.release()
  }
}
