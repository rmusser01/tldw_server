import type {
  DetectedMediaType,
  WizardQueueItem,
  QueueItemValidation
} from "./types"
import { normalizeUrlForDedupe } from "@/entries/shared/ingest-payloads"
import {
  createQuickIngestId,
  getQuickIngestFileSizeError
} from "./constants"

const hostnameMatches = (hostname: string, host: string) =>
  hostname === host || hostname.endsWith(`.${host}`)

export const parseQueueUrls = (input: string): string[] =>
  input
    .split(/\r?\n|,\s+(?=https?:\/\/)|[ \t]+(?=https?:\/\/)/i)
    .map((url) => url.trim())
    .filter(Boolean)

export const isValidQueueUrl = (raw: string): boolean => {
  if (!raw.trim() || /\s|,https?:\/\//i.test(raw.trim())) return false
  try {
    const url = new URL(raw.trim())
    return url.protocol === "https:" || url.protocol === "http:"
  } catch {
    return false
  }
}

export const detectTypeFromUrl = (url: string): DetectedMediaType => {
  try {
    const parsed = new URL(url)
    const pathname = parsed.pathname.toLowerCase()
    const hostname = parsed.hostname.toLowerCase()
    // Check common file extensions in URL path
    const ext = pathname.split(".").pop() || ""
    if (["mp3", "wav", "ogg", "flac", "m4a"].includes(ext)) return "audio"
    if (["mp4", "mkv", "ogm", "avi", "mov", "webm"].includes(ext)) return "video"
    if (ext === "pdf") return "pdf"
    if (["epub", "mobi"].includes(ext)) return "ebook"
    if (["docx", "txt", "rtf", "md", "markdown", "xml", "json"].includes(ext))
      return "document"
    // YouTube and common video platforms
    if (
      hostnameMatches(hostname, "youtube.com") ||
      hostnameMatches(hostname, "youtu.be")
    )
      return "video"
    if (hostnameMatches(hostname, "vimeo.com")) return "video"
    if (hostnameMatches(hostname, "soundcloud.com")) return "audio"
    if (hostnameMatches(hostname, "spotify.com")) return "audio"
    // Default for URLs is web
    return "web"
  } catch {
    return "web"
  }
}

export const validateQueueItem = (
  item: WizardQueueItem
): QueueItemValidation => {
  const errors: string[] = []

  if (item.url) {
    if (!isValidQueueUrl(item.url)) {
      errors.push("Invalid URL format")
    }
  }

  if (item.file) {
    const sizeError = getQuickIngestFileSizeError(item.file)
    if (sizeError) errors.push(sizeError)
  }

  if (item.detectedType === "unknown") {
    errors.push(
      "Unsupported file type. Quick Ingest supports PDF, EPUB, DOCX, TXT/RTF, Markdown, HTML, XML, JSON, audio, and video."
    )
  }

  return {
    valid: errors.length === 0,
    errors: errors.length > 0 ? errors : undefined
  }
}

export const createUrlQueueItems = (input: string): WizardQueueItem[] =>
  parseQueueUrls(input).map((url) => {
    const detectedType = detectTypeFromUrl(url)
    const item: WizardQueueItem = {
      id: createQuickIngestId(),
      kind: "url",
      url,
      detectedType,
      icon: "Globe",
      fileSize: 0,
      validation: { valid: true }
    }
    item.validation = validateQueueItem(item)
    return item
  })

// Older sessions do not distinguish a generated filename from a real upload of that name.
// Offer both recovery methods for those stubs until the user identifies the source.
export const canPasteQueueItem = (item: WizardQueueItem): boolean =>
  item.fileOrigin === "paste" ||
  (!item.fileOrigin && !item.file && /^pasted-text(?:-\d+)?\.txt$/.test(item.fileName || ""))

export function restoreQueueFile(
  item: WizardQueueItem,
  file: File,
  origin: "paste" | "upload",
  mismatchMessage: string,
  detected?: Pick<WizardQueueItem, "detectedType" | "icon">,
): WizardQueueItem {
  if (origin === "upload" && !item.file && (file.name !== item.fileName || file.size !== item.fileSize)) {
    return { ...item, validation: { valid: false, errors: [mismatchMessage] } }
  }
  const updated = {
    ...item, ...detected, file, fileName: file.name, fileSize: file.size, mimeType: file.type,
    fileOrigin: origin,
  }
  return { ...updated, validation: validateQueueItem(updated) }
}

export type QueueExclusionReason = "invalid" | "unselected" | "duplicate"
export type QueueEligibility = {
  reasons: Map<WizardQueueItem, QueueExclusionReason | null>
  eligible: WizardQueueItem[]
  eligibleById: Map<string, WizardQueueItem>
}

export function classifyQueueItems(items: WizardQueueItem[]): QueueEligibility {
  const reasons = new Map<WizardQueueItem, QueueExclusionReason | null>()
  const eligible: WizardQueueItem[] = []
  const eligibleById = new Map<string, WizardQueueItem>()
  const seen = new Set<string>()

  for (const item of items) {
    if (!reasons.has(item)) {
      const unselected = item.conferenceOverride?.selected === false
      const playlistStatus = item.playlist?.duplicateStatus
      const policy = item.conferenceOverride?.duplicatePolicy
      const skipPlaylistDuplicate =
        !item.processAgain &&
        (playlistStatus === "duplicate_existing" || playlistStatus === "duplicate_in_batch") &&
        (!policy || policy === "skip")

      let duplicate = skipPlaylistDuplicate
      if (item.validation.valid && !unselected && !skipPlaylistDuplicate) {
        let key: string | null = null
        if (item.url) key = `url:${normalizeUrlForDedupe(item.url)}`
        else if (item.fileName) key = `file:${item.fileSize}:${item.fileName}`
        if (key !== null) {
          duplicate = !item.processAgain && seen.has(key)
          seen.add(key)
        }
      }

      const invalid = !item.validation.valid || (item.file && getQuickIngestFileSizeError(item.file))
      let reason: QueueExclusionReason | null = null
      if (invalid) reason = "invalid"
      else if (unselected) reason = "unselected"
      else if (duplicate) reason = "duplicate"
      reasons.set(item, reason)
    }

    if (!reasons.get(item)) {
      eligible.push(item)
      if (!eligibleById.has(item.id)) eligibleById.set(item.id, item)
    }
  }
  return { reasons, eligible, eligibleById }
}

// Bulk callers share the classification for their entire queue.
export function getQueueItemExclusionReason(item: WizardQueueItem, items: WizardQueueItem[]) {
  const preceding = items.slice(0, items.indexOf(item))
  return classifyQueueItems([...preceding, item]).reasons.get(item) ?? null
}

export const getEligibleQueueItems = (items: WizardQueueItem[]): WizardQueueItem[] =>
  classifyQueueItems(items).eligible
