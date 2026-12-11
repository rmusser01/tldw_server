import { createSafeStorage } from "@/utils/safe-storage"
import { toBase64 } from "@/utils/to-source"
import { createLocalRegistryBucket } from "./settings/local-bucket"

export type PlayerProfile = {
  id: string
  name: string
  description: string
  portrait?: string
}

export type PlayerLibrary = {
  profiles: PlayerProfile[]
  defaultId?: string
  characters: Record<string, string>
  /** Keep this read token on edits so an outdated tab cannot replace another edit. */
  readonly revision?: string
}

const libraries = createLocalRegistryBucket<PlayerLibrary>({ prefix: "registry:player-personas:" })
const portraitLimit = 512 * 1024
const portraitError = () => new Error("Choose a PNG, JPEG or WebP portrait up to 512 KiB.")
const isObject = (value: unknown): value is Record<string, unknown> =>
  !!value && typeof value === "object" && !Array.isArray(value)

// Check inline data on every read as well as import, before it can reach an image src.
function validatePortrait(value: unknown): string {
  if (typeof value !== "string" || value.length > 32 + Math.ceil(portraitLimit / 3) * 4)
    throw portraitError()
  const match = /^data:image\/(png|jpeg|webp);base64,([a-zA-Z0-9+/]+={0,2})$/.exec(value)
  if (!match) throw portraitError()
  let bytes: string
  try {
    bytes = atob(match[2])
  } catch {
    throw portraitError()
  }
  const valid =
    match[1] === "png"
      ? bytes.startsWith("\x89PNG\r\n\x1a\n")
      : match[1] === "jpeg"
        ? bytes.startsWith("\xff\xd8\xff")
        : bytes.startsWith("RIFF") && bytes.slice(8, 12) === "WEBP"
  if (!valid || bytes.length > portraitLimit) throw portraitError()
  return value
}

async function checkImage(value: unknown): Promise<string> {
  const dataUrl = validatePortrait(value)
  const image = new Image()
  image.src = dataUrl
  try {
    await image.decode()
  } catch {
    throw portraitError()
  }
  if (image.naturalWidth > 4096 || image.naturalHeight > 4096)
    throw new Error("Use a portrait no larger than 4096 pixels on each side.")
  return dataUrl
}

export async function readPlayerPortrait(file: File): Promise<string> {
  if (file.size > portraitLimit || !["image/png", "image/jpeg", "image/webp"].includes(file.type))
    throw portraitError()
  return checkImage(await toBase64(file))
}

/** Keep prompt text literal and apply the server's Unicode code point limits. */
export function validatePlayerProfile(profile: PlayerProfile): PlayerProfile {
  if (
    !profile ||
    typeof profile.id !== "string" ||
    !/^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/.test(profile.id)
  )
    throw new Error("Invalid player profile ID.")
  const name = typeof profile.name === "string" ? profile.name.trim() : ""
  if (!name || [...name].length > 128 || /[\p{Cc}\p{Cf}\p{Cs}\p{Zl}\p{Zp}]/u.test(profile.name))
    throw new Error("Use a single-line player name of 1–128 characters.")
  const description =
    typeof profile.description === "string" ? profile.description.replace(/\r\n?/g, "\n") : null
  if (
    description === null ||
    [...description].length > 2000 ||
    /[\p{Cc}\p{Cf}\p{Cs}]/u.test(description.replace(/[\t\n]/g, ""))
  )
    throw new Error("Use a plain text player description of up to 2000 characters.")
  const result: PlayerProfile = { id: profile.id, name, description }
  if (profile.portrait !== undefined) result.portrait = validatePortrait(profile.portrait)
  return result
}

function importedProfile(name: unknown, description: unknown = ""): PlayerProfile {
  if (typeof name !== "string" || typeof description !== "string")
    throw new Error("Player names and descriptions must be text.")
  return validatePlayerProfile({ id: crypto.randomUUID(), name, description })
}

/** Import local identities only. SillyTavern avatar paths, connections and defaults stay external. */
export async function importPlayerProfiles(file: File): Promise<PlayerProfile[]> {
  if (file.size > 2 * 1024 * 1024) throw new Error("Choose a player JSON file up to 2 MiB.")
  const text = await file.text()
  let data: unknown
  try {
    data = JSON.parse(text)
  } catch {
    throw new Error("Invalid player JSON.")
  }
  if (!isObject(data)) throw new Error("Choose a player profile or SillyTavern persona backup.")
  if (!("personas" in data) && !("persona_descriptions" in data)) {
    const profile = importedProfile(data.name, data.description)
    if (data.portrait !== undefined) profile.portrait = await checkImage(data.portrait)
    return [profile]
  }
  const { personas, persona_descriptions: descriptions } = data
  if (!isObject(personas) || !isObject(descriptions) || !Object.keys(personas).length)
    throw new Error("Choose a SillyTavern backup containing at least one persona.")
  return Object.entries(personas).map(([key, name]) => {
    const details = Object.hasOwn(descriptions, key) ? descriptions[key] : undefined
    if (details !== undefined && !isObject(details))
      throw new Error("Invalid SillyTavern persona description.")
    return importedProfile(name, isObject(details) ? details.description : "")
  })
}

function validateOwner(ownerKey: string): void {
  if (!/^[a-f0-9]{64}$/.test(ownerKey))
    throw new Error("Verify your account before using player profiles.")
}

// Rebuild the stored shape to discard unrelated properties and links to deleted profiles.
function validateLibrary(library: PlayerLibrary): PlayerLibrary {
  if (!Array.isArray(library?.profiles) || !isObject(library.characters))
    throw new Error("Invalid player library.")
  const profiles = library.profiles.map(validatePlayerProfile)
  const ids = new Set(profiles.map((profile) => profile.id))
  if (ids.size !== profiles.length) throw new Error("Duplicate player profile ID.")
  const characters = Object.fromEntries(
    Object.entries(library.characters).filter(([, id]) => ids.has(id))
  )
  const result: PlayerLibrary = { profiles, characters }
  if (library.defaultId && ids.has(library.defaultId)) result.defaultId = library.defaultId
  return result
}

const revisionFor = (ownerKey: string, updatedAt?: number) =>
  ownerKey + ":" + (updatedAt ?? "empty")

export async function readPlayerLibrary(ownerKey: string): Promise<PlayerLibrary> {
  validateOwner(ownerKey)
  const record = await libraries.get(ownerKey, { failClosed: true })
  const library = record ? validateLibrary(record.value) : { profiles: [], characters: {} }
  return { ...library, revision: revisionFor(ownerKey, record?.updatedAt) }
}

export async function savePlayerLibrary(
  ownerKey: string,
  library: PlayerLibrary,
  isCurrent: () => boolean
): Promise<void> {
  validateOwner(ownerKey)
  if (!isCurrent()) throw new Error("The active account changed.")
  const proposal = validateLibrary(library)
  const original = await libraries.get(ownerKey, { failClosed: true })
  if (
    (original || library.revision !== undefined) &&
    library.revision !== revisionFor(ownerKey, original?.updatedAt)
  )
    throw new Error("The player library changed. Reload it and review your edit.")
  const updatedAt = Math.max(Date.now(), (original?.updatedAt ?? 0) + 1)
  if (!(await libraries.set(ownerKey, proposal, updatedAt, original, isCurrent)))
    throw new Error(
      "Could not save player profiles on this device. Reload the library and try again."
    )
}

export function watchPlayerLibrary(ownerKey: string, refresh: () => void): () => void {
  validateOwner(ownerKey)
  const storage = createSafeStorage({ area: "local" })
  const watch = { [libraries.buildKey(ownerKey)]: refresh }
  storage.watch(watch)
  return () => {
    storage.unwatch(watch)
  }
}

export function resolvePlayerDefault(
  library: PlayerLibrary,
  characterId: string
): { profile: PlayerProfile; source: "character" | "account" } | null {
  const character = library.profiles.find(
    (profile) => profile.id === library.characters[characterId]
  )
  if (character) return { profile: character, source: "character" }
  const account = library.profiles.find((profile) => profile.id === library.defaultId)
  return account ? { profile: account, source: "account" } : null
}
