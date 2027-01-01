import { resolveRecipePersistenceOwnerView } from "@/services/recipe-persistence-uncertainty"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"
import type { TldwTtsModelCapabilities, TldwTtsProviderCapabilities, TldwTtsProvidersInfo } from "@/services/tldw/audio-providers"
import { allowsManualGatewayVoice, gatewayModelVoiceIds, isPartialTtsDiscovery } from "@/services/tldw/tts-catalog-voices"
import { createLocalRegistryBucket, type LocalRegistryRecord } from "./local-bucket"

export const DEFAULT_TLDW_TTS_MODEL = "KittenML/kitten-tts-nano-0.8"
export const DEFAULT_TLDW_TTS_VOICE = "Bella"
export const SUPPORTED_TLDW_TTS_FORMATS = ["mp3", "opus", "aac", "flac", "wav", "pcm", "ogg", "webm", "ulaw"] as const

export type TtsVoiceMode = "catalog" | "manual"
export type TtsBackendSelection = {
  backend: string
  model: string
  voice: string
  voiceMode: TtsVoiceMode
  format: string
  allowFallback: boolean
}
export type TtsBackendPreferences = { version: 1; active: TtsBackendSelection; entries: TtsBackendSelection[] }
export type TtsPreferenceSurface = "settings" | "playground"
export type TtsPreferenceScope = readonly [revision: number, ownerId: string | null, authorizationRevision: string | null]
export const ttsPlaygroundPreferencesKey = (scope: TtsPreferenceScope) =>
  ["tts-playground-preferences", ...scope] as const
export type TtsPreferenceSnapshot = {
  scope: TtsPreferenceScope
  surface: TtsPreferenceSurface
  record: TtsBackendPreferences | null
  expected: LocalRegistryRecord<unknown> | null
  removalEpoch: number
}

const MAX_ENTRIES = 64
const MAX_RECORD_BYTES = 256 * 1024
const MAX_ID_LENGTH = 512
const bucket = createLocalRegistryBucket<unknown>({ prefix: "tts-backend-preferences:" })
const session = new Map<string, LocalRegistryRecord<unknown>>()
let sessionRevision = -1
let removalEpoch = 0

export const LEGACY_TTS_SELECTION: Readonly<TtsBackendSelection> = {
  backend: "legacy", model: DEFAULT_TLDW_TTS_MODEL, voice: DEFAULT_TLDW_TTS_VOICE,
  voiceMode: "catalog", format: "mp3", allowFallback: true
}

export const isCanonicalTtsGateway = (id: unknown): id is string =>
  id === "openrouter" || (typeof id === "string" && id.trim() === id && /^gateway:[a-z0-9][a-z0-9-]{0,62}$/.test(id))

export function resolveTtsSelectionFormat(
  current: string,
  provider?: TldwTtsProviderCapabilities | null,
  model?: TldwTtsModelCapabilities
): string {
  const formats = (model?.formats?.length ? model.formats :
    provider?.formats?.length ? provider.formats : SUPPORTED_TLDW_TTS_FORMATS
  ).map((format) => format.toLowerCase()).filter(Boolean)
  const requested = current.toLowerCase()
  if (formats.includes(requested)) return requested
  return [model?.default_format, provider?.default_format, ...(model?.native_formats || []), formats[0]]
    .map((format) => format?.toLowerCase())
    .find((format): format is string => !!format && formats.includes(format)) || "mp3"
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value)

const boundedId = (value: unknown): value is string =>
  typeof value === "string" && value.length <= MAX_ID_LENGTH * 2 &&
  Array.from(value).length <= MAX_ID_LENGTH && !/[\p{C}\p{Zl}\p{Zp}]/u.test(value)

const normalizeSelection = (value: unknown): TtsBackendSelection | null => {
  if (!isRecord(value)) return null
  const { backend, model, voice, voiceMode, format, allowFallback } = value
  if ((backend !== "legacy" && !isCanonicalTtsGateway(backend)) ||
    !boundedId(model) || !model.trim() || !boundedId(voice) ||
    (voiceMode !== "catalog" && voiceMode !== "manual") ||
    typeof format !== "string" || !(SUPPORTED_TLDW_TTS_FORMATS as readonly string[]).includes(format) ||
    typeof allowFallback !== "boolean") return null
  return { backend, model, voice, voiceMode, format, allowFallback }
}

const encodedSize = (record: unknown) => new TextEncoder().encode(JSON.stringify(record)).length

export function rememberTtsBackendSelection(
  previous: TtsBackendPreferences | null, active: TtsBackendSelection
): TtsBackendPreferences {
  const entries = [active, ...(previous?.entries ?? []).filter((entry) => entry.backend !== active.backend)]
    .slice(0, MAX_ENTRIES)
  const result: TtsBackendPreferences = { version: 1, active, entries }
  while (entries.length > 1 && encodedSize(result) > MAX_RECORD_BYTES) entries.pop()
  return result
}

export function normalizeTtsBackendPreferences(value: unknown): TtsBackendPreferences | null {
  if (!isRecord(value) || value.version !== 1 || !Array.isArray(value.entries) || encodedSize(value) > MAX_RECORD_BYTES) return null
  const entries = new Map<string, TtsBackendSelection>()
  for (const entry of value.entries) {
    const selection = normalizeSelection(entry)
    if (selection && !entries.has(selection.backend)) entries.set(selection.backend, selection)
    if (entries.size === MAX_ENTRIES) break
  }
  const active = normalizeSelection(value.active)
  if (!active && entries.size === 0) return null
  return rememberTtsBackendSelection(
    { version: 1, active: LEGACY_TTS_SELECTION, entries: [...entries.values()] },
    active ?? LEGACY_TTS_SELECTION
  )
}

const configuredVoice = (caps?: TldwTtsModelCapabilities) => caps?.default_voice || caps?.voices?.[0] || ""

export function restoreTtsBackendSelection(
  saved: TtsBackendSelection | null | undefined,
  defaults: TtsBackendSelection,
  capability?: TldwTtsProviderCapabilities | null
): TtsBackendSelection {
  const previous = saved?.backend === defaults.backend ? saved : null
  if (defaults.backend === "legacy") return previous ?? defaults
  if (!capability?.models || isPartialTtsDiscovery(capability.discovery)) return previous ?? defaults

  const retainedModel = previous && capability.models.includes(previous.model) ? previous : null
  const model = retainedModel?.model ||
    (capability.default_model && capability.models.includes(capability.default_model) ? capability.default_model : capability.models[0]) || ""
  const caps = capability.model_capabilities?.[model]
  const retainVoice = retainedModel && (!caps ||
    (retainedModel.voiceMode === "manual" && allowsManualGatewayVoice(caps)) ||
    (retainedModel.voiceMode === "catalog" && gatewayModelVoiceIds(caps).includes(retainedModel.voice))
  )
  const voice = retainVoice ? retainedModel.voice : configuredVoice(caps)
  return {
    backend: defaults.backend, model, voice,
    voiceMode: retainVoice ? retainedModel.voiceMode : voice ? "catalog" : "manual",
    format: resolveTtsSelectionFormat(retainedModel?.format ?? defaults.format, capability, caps),
    allowFallback: capability.fallback?.available !== false && (previous?.allowFallback ?? defaults.allowFallback)
  }
}

/** Unsuccessful or partial catalogs cannot replace a remembered choice. */
export function chooseTtsBackendSelection(
  history: TtsBackendPreferences | null, backend: string, catalog?: TldwTtsProvidersInfo | null,
): TtsBackendSelection {
  const id = isCanonicalTtsGateway(backend) ? backend : "legacy"
  const defaults = id === "legacy" ? LEGACY_TTS_SELECTION :
    { ...LEGACY_TTS_SELECTION, backend: id, model: "", voice: "", voiceMode: "manual" as const }
  return restoreTtsBackendSelection(
    history?.entries.find((entry) => entry.backend === id), defaults, catalog?.providers[id]
  )
}

export const ttsSelectionFields = (selection: TtsBackendSelection) => ({
  tldwTtsBackend: selection.backend === "legacy" ? "" : selection.backend,
  tldwTtsModel: selection.model,
  tldwTtsVoice: selection.voice,
  tldwTtsVoiceMode: selection.voiceMode,
  tldwTtsResponseFormat: selection.format,
  tldwAllowFallback: selection.allowFallback
})

export const ttsSelectionFromFields = (fields: ReturnType<typeof ttsSelectionFields>): TtsBackendSelection => ({
  backend: fields.tldwTtsBackend || "legacy",
  model: fields.tldwTtsModel,
  voice: fields.tldwTtsVoice,
  voiceMode: fields.tldwTtsVoiceMode,
  format: fields.tldwTtsResponseFormat,
  allowFallback: fields.tldwAllowFallback
})

export function withoutTtsSelectionFields<T extends Partial<ReturnType<typeof ttsSelectionFields>>>(values: T) {
  const {
    tldwTtsBackend: _backend, tldwTtsModel: _model, tldwTtsVoice: _voice,
    tldwTtsVoiceMode: _mode, tldwTtsResponseFormat: _format, tldwAllowFallback: _fallback,
    ...unrelated
  } = values
  return unrelated
}

const assertCurrent = (scope: TtsPreferenceScope, epoch = removalEpoch) => {
  if (scope[0] !== getAuthConnectionRevision() || epoch !== removalEpoch) throw new Error("The TTS account or server changed.")
  if (sessionRevision !== scope[0]) {
    session.clear()
    sessionRevision = scope[0]
  }
}

export async function captureTtsPreferenceScope(): Promise<TtsPreferenceScope> {
  const revision = getAuthConnectionRevision()
  const epoch = removalEpoch
  const owner = await resolveRecipePersistenceOwnerView()
  const scope = [revision, owner?.ownerId ?? null, owner?.authorizationRevision ?? null] as const
  assertCurrent(scope, epoch)
  return scope
}

const scopeKey = (ownerId: string, surface: TtsPreferenceSurface) => JSON.stringify([ownerId, surface])
const sessionKey = (scope: TtsPreferenceScope, surface: TtsPreferenceSurface) => JSON.stringify([scope, surface])

/** Durable conditional writes need Web Locks; HTTP LAN pages can use memory instead. */
export const supportsTtsPreferencePersistence = () =>
  typeof navigator !== "undefined" && typeof navigator.locks?.request === "function"

export async function loadTtsBackendPreferences(
  scope: TtsPreferenceScope, surface: TtsPreferenceSurface
): Promise<TtsPreferenceSnapshot> {
  const epoch = removalEpoch
  assertCurrent(scope, epoch)
  const ownerId = scope[1]
  const expected = ownerId && supportsTtsPreferencePersistence()
    ? await bucket.get(scopeKey(ownerId, surface), { failClosed: true })
    : session.get(sessionKey(scope, surface)) ?? null
  assertCurrent(scope, epoch)
  return { scope, surface, record: normalizeTtsBackendPreferences(expected?.value), expected, removalEpoch: epoch }
}

export async function saveTtsBackendPreferences(
  snapshot: TtsPreferenceSnapshot, record: TtsBackendPreferences
): Promise<TtsPreferenceSnapshot> {
  const { scope, surface, expected, removalEpoch: epoch } = snapshot
  assertCurrent(scope, epoch)
  const active = normalizeSelection(record.active)
  if (!active) throw new Error("Choose a valid speech model, voice and format before saving.")
  const next = normalizeTtsBackendPreferences(record)
  if (!next) throw new Error("The TTS preferences are too large or invalid.")
  const ownerId = scope[1]
  const durable = ownerId !== null && supportsTtsPreferencePersistence()
  const stored = { value: next, updatedAt: Date.now() }
  let saved: boolean
  if (ownerId) {
    const owner = await resolveRecipePersistenceOwnerView()
    // A durable record survives credential rotation; the session is scoped to the current authority.
    if (owner?.ownerId !== ownerId || (!durable && owner.authorizationRevision !== scope[2])) {
      throw new Error("The TTS account or server changed.")
    }
    assertCurrent(scope, epoch)
  }
  if (durable) {
    saved = await bucket.set(scopeKey(ownerId, surface), next, stored.updatedAt, expected,
      () => scope[0] === getAuthConnectionRevision() && epoch === removalEpoch)
  } else {
    const key = sessionKey(scope, surface)
    const current = session.get(key)
    // Query caching can copy snapshots; compare their revisions, not object identity.
    saved = current?.updatedAt === expected?.updatedAt
    if (saved) {
      if (current) stored.updatedAt = Math.max(stored.updatedAt, current.updatedAt + 1)
      session.set(key, stored)
    }
  }
  assertCurrent(scope, epoch)
  if (!saved) throw new Error("Could not save speech preferences. Storage may be unavailable or another tab may have saved newer choices.")
  return { ...snapshot, record: next, expected: stored }
}

export async function readSavedTtsSelection(
  scope?: TtsPreferenceScope, mode: "active" | "legacy" = "active"
): Promise<TtsBackendSelection> {
  try {
    const { record } = await loadTtsBackendPreferences(scope ?? await captureTtsPreferenceScope(), "settings")
    return (mode === "active" ? record?.active : record?.entries.find((entry) => entry.backend === "legacy")) ?? LEGACY_TTS_SELECTION
  } catch {
    return LEGACY_TTS_SELECTION
  }
}

/** Only explicit sign-out or reset can remove the verified outgoing owner. */
export async function removeCurrentTtsBackendPreferences(scope: TtsPreferenceScope): Promise<void> {
  assertCurrent(scope)
  removalEpoch++
  session.clear()
  const ownerId = scope[1]
  // Clear the values but leave an empty revision: a first Save from another
  // tab must not compare equal to the original absence after removal.
  if (!ownerId) return
  const cleared = await Promise.all([
    bucket.set(scopeKey(ownerId, "settings"), null), bucket.set(scopeKey(ownerId, "playground"), null)
  ])
  if (!cleared.every(Boolean)) throw new Error("Could not clear saved speech preferences.")
}
