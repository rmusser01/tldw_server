import { clampBulkPriority } from "./worldBookBulkActionUtils"
import type { NormalizedWorldBookImportPayload } from "./worldBookInteropUtils"

type Fields = Record<string, unknown>
type Entry = NormalizedWorldBookImportPayload["entries"][number]

const isRecord = (value: unknown): value is Fields =>
  typeof value === "object" && value !== null && !Array.isArray(value)

export const sourceEntries = (source: unknown): unknown[] =>
  Array.isArray(source) ? source : isRecord(source) ? Object.values(source) : []

// Embedded character books use snake_case for the same options that standalone
// World Info stores in camelCase. Only recognized settings may produce active rules.
const canonical = (field: string) => field.replace(/_/g, "").toLowerCase()
const sourceFields = new Set([
  "uid", "id", "key", "keys", "keyword", "keysecondary", "secondarykeys", "keyssecondary",
  "comment", "name", "displayname", "content", "extensions", "enabled", "disable",
  "selective", "selectivelogic", "order", "insertionorder", "priority", "casesensitive",
  "matchwholewords", "wholeword", "regex", "useregex", "useprobability", "probability",
  "position", "depth", "role", "addmemo", "displayindex", "groupweight", "characterfilter",
  "scandepth"
])
const restrictedFields = new Set([
  "constant", "vectorized", "group", "groupoverride", "usegroupscoring", "triggers",
  "sticky", "cooldown", "delay", "excludeRecursion", "preventRecursion", "delayUntilRecursion",
  "matchPersonaDescription", "matchCharacterDescription", "matchCharacterPersonality",
  "matchCharacterDepthPrompt", "matchScenario", "matchCreatorNotes", "automationId",
  "characterFilterNames", "characterFilterTags", "ignoreBudget", "outletName"
].map(canonical))

const inUse = (value: unknown): boolean =>
  value != null && value !== false && value !== 0 && value !== "" &&
  !(Array.isArray(value) && value.length === 0)

const plainText = (value: unknown): string => typeof value === "string" ? value : ""

const keysFrom = (source: unknown): string[] => {
  const list = typeof source === "string" ? source.split(",") : source
  return Array.isArray(list)
    ? list.filter((key): key is string => typeof key === "string" && Boolean(key.trim()))
    : []
}

const needsCharacterFilter = (value: unknown): boolean => {
  if (!isRecord(value)) return inUse(value)
  return Object.entries(value).some(([key, setting]) =>
    key !== "isExclude" && inUse(setting)
  )
}

const standaloneFields = [
  "selectiveLogic", "displayIndex", "useProbability", "matchWholeWords", "caseSensitive",
  "delayUntilRecursion", "useGroupScoring", "matchCharacterDescription", "vectorized",
  "insertion_order"
]

export const hasStandaloneWorldInfoFields = (entry: unknown): boolean => {
  if (!isRecord(entry)) return false
  return standaloneFields.some((field) => field in entry) ||
    ("uid" in entry && Array.isArray(entry.key) && ("comment" in entry || "disable" in entry))
}

const secondaryModes = ["AND ANY", "NOT ALL", "NOT ANY", "AND ALL"]
const extensionOptions = new Set([
  "casesensitive", "matchwholewords", "selectivelogic", "probability", "useprobability", "scandepth",
  "position", "role", "depth", "displayindex", "groupweight", "characterfilter", "useregex"
])

function readRuleSettings(raw: Fields, restrictions: string[]): Map<string, unknown> {
  const settings = new Map<string, unknown>()

  // Inspect both layers. A restrictive extension must survive even when the
  // outer object carries an empty/default option with the same name.
  for (const fields of [raw, isRecord(raw.extensions) ? raw.extensions : {}]) {
    const known = fields === raw ? sourceFields : extensionOptions
    for (const [field, value] of Object.entries(fields)) {
      const key = canonical(field)
      if (key === "characterfilter" && needsCharacterFilter(value)) {
        restrictions.push("character or tag filter")
      } else if (key === "scandepth" && value != null) {
        restrictions.push(`scan depth ${value}`)
      } else if (restrictedFields.has(key)) {
        if (inUse(value)) restrictions.push(field)
      } else if (!known.has(key)) {
        restrictions.push(`unsupported field ${field}`)
      }
      if (value != null) {
        if (settings.has(key) && settings.get(key) !== value && ["casesensitive", "matchwholewords", "useprobability", "probability"].includes(key)) {
          restrictions.push(`conflicting ${field} settings`)
        }
        settings.set(key, value)
      }
    }
  }
  if (raw.extensions != null && !isRecord(raw.extensions)) restrictions.push("unreadable extensions")
  return settings
}

export function convertWorldInfoEntry(
  raw: unknown,
  index: number,
  format: "sillytavern" | "kobold",
  warnings: string[],
  bookRestrictions: string[]
): Entry | null {
  if (!isRecord(raw)) {
    warnings.push(`Skipped entry ${index + 1}. Expected a rule object.`)
    return null
  }
  const keys = [...new Set(keysFrom(raw.key ?? raw.keys ?? raw.keyword))]
  const sourceName = plainText(raw.comment) || plainText(raw.name) || plainText(raw.displayName)
  const label = sourceName || keys[0] || `entry ${index + 1}`
  const content = plainText(raw.content)
  const restrictions = [...bookRestrictions]
  const changes: string[] = []
  const settings = readRuleSettings(raw, restrictions)
  const secondarySources = [raw.keysecondary, raw.secondary_keys, raw.keys_secondary]
  const secondary = [...new Set(secondarySources.flatMap(keysFrom))]
  if (format === "sillytavern" && typeof (raw.key ?? raw.keys) === "string") {
    restrictions.push("primary keys stored as a single string")
  }
  const malformedSecondary = secondarySources.some((source) =>
    source != null && typeof source !== "string" &&
    !(Array.isArray(source) && source.every((key) => typeof key === "string"))
  )
  if (malformedSecondary) {
    restrictions.push("malformed secondary keys")
  }
  if (secondary.length) {
    const mode = settings.get("selectivelogic") ?? 0
    const logic = typeof mode === "number" ? secondaryModes[mode] : undefined
    const condition = `secondary keys ${logic || "(unknown mode)"} (${secondary.join(", ")})`
    if (raw.selective === false) changes.push(`omitted unused ${condition}`)
    else restrictions.push(condition)
  }
  const probability = settings.get("probability")
  if (settings.get("useprobability") !== false && probability != null && probability !== 100) {
    restrictions.push(`activation probability ${probability}%`)
  }
  if (inUse(settings.get("regex")) || inUse(settings.get("useregex")) ||
      keys.some((key) => /^\/[\s\S]+\/[a-z]*$/i.test(key.trim()))) {
    restrictions.push("source regex matching (keys retained as text)")
  }
  if (keys.some((key) => key.includes("{{")) || content.includes("{{")) {
    restrictions.push("SillyTavern macros")
  }
  if (/^[^\S\n]*@@/m.test(content)) restrictions.push("activation or placement decorator")
  if (!keys.length || !content.trim()) {
    const reasons = [...restrictions, !keys.length ? "missing primary keywords" : "", !content.trim() ? "missing content" : ""]
    warnings.push(`Skipped ${label}. ${reasons.filter(Boolean).join(", ")}.`)
    return null
  }

  const sourceOrder = raw.order ?? raw.insertion_order
  const priority = clampBulkPriority(raw.priority ?? sourceOrder, 50)
  if (sourceOrder != null && raw.priority != null) {
    changes.push(`source order ${sourceOrder} and budget priority ${raw.priority} use native priority ${priority}`)
  } else if (sourceOrder != null || raw.priority != null) {
    changes.push(`source order ${sourceOrder ?? raw.priority} becomes priority ${priority}`)
  }
  const placement = ["position", "role", "depth"]
    .filter((key) => settings.has(key))
    .map((key) => `${key} ${settings.get(key)}`)
  if (placement.length) {
    changes.push(`source ${placement.join(", ")} will use the World Info system message`)
  }

  const isST = format === "sillytavern"
  const caseSensitive = settings.get("casesensitive")
  const wholeWords = settings.get("matchwholewords") ?? settings.get("wholeword")
  const inherited = []
  if (isST && caseSensitive == null) inherited.push("case-sensitive")
  if (isST && wholeWords == null) inherited.push("whole-word")
  if (inherited.length) changes.push(`inherited matching settings use ${inherited.join(", ")} matching`)

  const flags = [caseSensitive, wholeWords, raw.enabled, raw.disable, raw.selective]
  if (flags.some((flag) => flag != null && typeof flag !== "boolean")) {
    restrictions.push("unrecognized matching or activation flag")
  }
  if (restrictions.length) changes.unshift(`imported disabled due to ${[...new Set(restrictions)].join(", ")}`)
  if (changes.length) warnings.push(`${label} — ${changes.join(". ")}.`)
  return {
    keywords: keys,
    content,
    priority,
    enabled: !restrictions.length && raw.enabled !== false && raw.disable !== true,
    case_sensitive: typeof caseSensitive === "boolean" ? caseSensitive : isST,
    whole_word_match: typeof wholeWords === "boolean" ? wholeWords : true,
    regex_match: false,
    metadata: sourceName ? { source_name: sourceName } : undefined
  }
}
