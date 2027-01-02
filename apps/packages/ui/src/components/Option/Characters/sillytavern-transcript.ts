/** Inspect a one-to-one SillyTavern export before constructing a separate native chat. */
type JsonRecord = Record<string, unknown>
type Turn = { role: "user" | "assistant"; text: string; alternatives: string[]; timestamp: string }
export type TranscriptPreview = {
  character: string
  player: string
  createdAt: string
  turns: Turn[]
  warnings: string[]
}
export type TranscriptModel = { provider: string; model: string }

function isRecord(value: unknown): value is JsonRecord {
  return !!value && typeof value === "object" && !Array.isArray(value)
}

function hasValue(value: unknown): boolean {
  if (Array.isArray(value)) return value.length > 0
  if (isRecord(value)) return Object.keys(value).length > 0
  return value != null && value !== "" && value !== false
}

function warnFields(
  row: JsonRecord,
  known: string[],
  line: number,
  warnings: string[],
  prefix = ""
) {
  const fields = Object.keys(row).filter(
    (key) => !known.includes(key) && (row[key] === false || hasValue(row[key]))
  )
  const names: Record<string, string> = {
    "chat_metadata.authors_note": "the author’s note",
    "extra.image": "the attached image",
    "extra.audio": "the attached audio",
    "extra.video": "the attached video",
    "extra.branches": "links to other chat files"
  }
  const describe = (field: string) => (names[field] ? names[field] + " (" + field + ")" : field)
  if (fields.length)
    warnings.push(
      "Line " + line + " omits " + fields.map((key) => describe(prefix + key)).join(", ") + "."
    )
}

function checkGroup(row: JsonRecord, line: number) {
  for (const field of [
    "group",
    "group_id",
    "groupId",
    "members",
    "is_group",
    "group_members",
    "original_avatar"
  ]) {
    if (hasValue(row[field]))
      throw new Error("Line " + line + " identifies a group. Choose a one-to-one chat export.")
  }
}

function speaker(name: unknown, label: string, previous?: string): string {
  if (typeof name !== "string" || !name.trim())
    throw new Error("The " + label + " speaker needs a name.")
  const result = name.trim()
  if (
    label === "player" &&
    (/[\p{Cc}\p{Cf}\p{Cs}\p{Zl}\p{Zp}]/u.test(name) || [...result].length > 128)
  ) {
    throw new Error(
      "Choose a player name up to 128 characters without control, formatting or line-separator characters."
    )
  }
  if (previous && result !== previous)
    throw new Error(
      "Multiple " +
        label +
        " names appear in this chat (" +
        previous +
        ", " +
        result +
        "). Choose a one-to-one export."
    )
  return result
}

function headerSpeaker(name: unknown, label: string) {
  return name == null || name === "" || name === "unused" ? undefined : speaker(name, label)
}

// Missing zones in legacy ST dates cannot be inferred from the importing browser.
function timestamp(value: unknown, now: Date): string | undefined {
  if (
    typeof value === "number" &&
    Number.isSafeInteger(value) &&
    value >= 0 &&
    value <= now.getTime()
  ) {
    return new Date(value).toISOString()
  }
  if (
    typeof value !== "string" ||
    !/^\d{4}-\d\d-\d\d[T ]\d\d:\d\d(:\d\d(\.\d+)?)?(Z|[+-]\d\d:\d\d)$/i.test(value)
  )
    return
  const [year, month, day] = value.slice(0, 10).split("-").map(Number)
  if (month < 1 || month > 12 || day < 1 || day > new Date(Date.UTC(year, month, 0)).getUTCDate())
    return
  const instant = Date.parse(value)
  if (Number.isFinite(instant) && instant <= now.getTime()) return new Date(instant).toISOString()
}

function alternatives(row: JsonRecord, line: number, warnings: string[]): string[] {
  const swipes = row.swipes
  if (swipes == null || (Array.isArray(swipes) && !swipes.length)) return []
  if (!Array.isArray(swipes)) throw new Error("Line " + line + " has unreadable swipes.")
  if (row.is_user) {
    warnings.push(
      "Line " + line + " keeps only the visible player message and omits player swipe variants."
    )
    return []
  }
  const selected =
    typeof row.swipe_id === "number" &&
    Number.isInteger(row.swipe_id) &&
    row.swipe_id >= 0 &&
    row.swipe_id < swipes.length
      ? row.swipe_id
      : swipes.indexOf(row.mes)
  const edited = selected === -1 || swipes[selected] !== row.mes
  if (edited)
    warnings.push(
      "Line " +
        line +
        " uses the visible edited reply and keeps the saved swipe texts as alternatives."
    )
  const result: string[] = []
  let empty = 0
  swipes.forEach((swipe, index) => {
    if (!edited && index === selected) return
    if (typeof swipe === "string" && swipe.trim()) result.push(swipe)
    else empty++
  })
  if (empty) warnings.push("Line " + line + " omits " + empty + " empty or non-text swipe(s).")
  return result
}

export function inspectTranscript(text: string, now = new Date()): TranscriptPreview {
  const warnings: string[] = []
  let player: string | undefined
  let character: string | undefined
  let createdAt: string | undefined
  const turns: Turn[] = []
  let firstRecord = true
  let headerLine: number | undefined
  let lastTime: string | undefined
  const missingTimes: number[] = []
  for (const [index, raw] of text
    .replace(/^\uFEFF/, "")
    .split(/\r?\n/)
    .entries()) {
    if (!raw.trim()) continue
    const line = index + 1
    let row: unknown
    try {
      row = JSON.parse(raw)
    } catch {
      throw new Error("Line " + line + " contains invalid JSON.")
    }
    if (!isRecord(row)) throw new Error("Line " + line + " needs a JSON object.")
    checkGroup(row, line)
    if (isRecord(row.chat_metadata)) checkGroup(row.chat_metadata, line)
    const header =
      firstRecord &&
      !("mes" in row) &&
      ("user_name" in row || "character_name" in row || "chat_metadata" in row)
    firstRecord = false
    if (header) {
      headerLine = line
      player = headerSpeaker(row.user_name, "player")
      character = headerSpeaker(row.character_name, "character")
      createdAt = timestamp(row.create_date, now)
      warnFields(
        row,
        ["user_name", "character_name", "create_date", "chat_metadata"],
        line,
        warnings
      )
      if (isRecord(row.chat_metadata))
        warnFields(row.chat_metadata, [], line, warnings, "chat_metadata.")
      else if (hasValue(row.chat_metadata))
        warnings.push("Line " + line + " omits unreadable chat metadata.")
      continue
    }
    if ("is_system" in row && typeof row.is_system !== "boolean")
      throw new Error("Line " + line + " has an ambiguous system flag.")
    if (isRecord(row.extra) && row.extra.type === "narrator") {
      warnings.push(
        "Line " +
          line +
          " skips a narrator turn. Its system role has no one-to-one speaker mapping."
      )
      continue
    }
    if (row.is_system === true) {
      warnings.push("Line " + line + " skips a hidden/system record.")
      continue
    }
    if (typeof row.is_user !== "boolean")
      throw new Error("Line " + line + " needs a boolean is_user speaker role.")
    if (row.is_user) player = speaker(row.name, "player", player)
    else character = speaker(row.name, "character", character)
    if (typeof row.mes !== "string" || !row.mes.trim())
      throw new Error("Line " + line + " has no importable message text.")
    const importedTime = timestamp(row.send_date, now)
    let time = importedTime
    if (!time || (lastTime && time < lastTime)) {
      warnings.push(
        "Line " +
          line +
          " has a missing, ambiguous, future or out-of-order date. It uses the preceding dated turn, next dated turn, chat creation date or import time, in that order."
      )
      time = lastTime
    }
    if (time) {
      // Only the prefix before the first usable date needs backfilling.
      for (const unresolved of missingTimes) turns[unresolved].timestamp = time
      missingTimes.length = 0
      lastTime = time
    } else missingTimes.push(turns.length)
    warnFields(
      row,
      [
        "name",
        "is_user",
        "is_system",
        "mes",
        "send_date",
        "swipes",
        "swipe_id",
        "swipe_info",
        "extra"
      ],
      line,
      warnings
    )
    if (isRecord(row.extra)) {
      checkGroup(row.extra, line)
      if (typeof row.extra.display_text === "string" && row.extra.display_text !== row.mes) {
        warnings.push(
          "Line " + line + " has a display-text override. The copy keeps saved message text."
        )
      }
      warnFields(
        row.extra,
        typeof row.extra.display_text === "string" ? ["display_text"] : [],
        line,
        warnings,
        "extra."
      )
    } else if (hasValue(row.extra))
      warnings.push("Line " + line + " omits unreadable extra metadata.")
    if (hasValue(row.swipe_info))
      warnings.push(
        "Line " +
          line +
          " uses the visible turn date for every swipe and omits swipe_info dates and generation metadata."
      )
    const variants = alternatives(row, line, warnings)
    if (
      [row.mes, ...variants].some((value) =>
        /!\[[^\]\n]{0,512}\](?:\(|\[)|<(?:img|audio|video|source)\b/i.test(value)
      )
    ) {
      warnings.push(
        "Line " + line + " keeps inline media references in the text. Linked files are not copied."
      )
    }
    turns.push({
      role: row.is_user ? "user" : "assistant",
      text: row.mes,
      alternatives: variants,
      timestamp: time || ""
    })
  }
  if (!turns.length) throw new Error("The transcript has no visible text turns.")
  if (!character || !player)
    throw new Error("The export must identify one character and one player.")
  if (character === player)
    throw new Error("Choose a transcript with distinct player and character speaker names.")
  for (const unresolved of missingTimes)
    turns[unresolved].timestamp = createdAt || now.toISOString()
  if (!createdAt) {
    createdAt = turns[0].timestamp
    if (headerLine)
      warnings.push(
        "Line " + headerLine + " has no usable creation date. The copy uses the first turn date."
      )
  }
  return { character, player, createdAt, turns, warnings }
}

/** Fresh ids are allocated once per review; the same payload can be safely retried. */
export function makeTranscriptCopy(
  preview: TranscriptPreview,
  title: string,
  characterId: number,
  model: TranscriptModel
) {
  const id = crypto.randomUUID()
  const messages: {
    id: string
    role: Turn["role"]
    content: string
    timestamp: string
    parent_message_id: string | null
  }[] = []
  let parent: string | null = null
  for (const turn of preview.turns) {
    for (const content of [...turn.alternatives, turn.text]) {
      // The server orders equal timestamps by id. Keep the visible reply last on a cold return.
      const messageId = id + "_" + String(messages.length).padStart(8, "0")
      messages.push({
        id: messageId,
        parent_message_id: parent,
        role: turn.role,
        content,
        timestamp: turn.timestamp
      })
    }
    parent = messages[messages.length - 1].id
  }
  return {
    id,
    title,
    character_id: characterId,
    roleplay_setup: { ...model, player_name: preview.player },
    created_at: preview.createdAt,
    messages
  }
}
