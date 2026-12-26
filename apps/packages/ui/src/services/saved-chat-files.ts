import { create } from "zustand"
import type { ClientPath } from "@/services/tldw/openapi-guard"
import { toChatScopeParams, type ChatScope } from "@/types/chat-scope"

export class SavedChatFileError extends Error {
  constructor(
    readonly reason: "fileLimit" | "invalidFile" | "fileMismatch" | "accountChanged",
    message: string
  ) {
    super(message)
  }
}

export type SavedChatFile = {
  position: number
  display_name: string | null
  mime_type: string
  size_bytes: number
  sha256: string
}
export type SavedChatFileSet = { ownerKey: string; files: SavedChatFile[] }
export type SavedChatFileInput = {
  display_name: string
  mime_type: string
  data_base64: string
}

const downloadPath =
  "/api/v1/chats/{chat_id}/messages/{message_id}/attachments/{position}" satisfies ClientPath

export function supportsSavedChatDownloads(
  spec: { paths?: Record<string, Record<string, unknown>> } | null | undefined
): boolean {
  return Boolean(spec?.paths?.[downloadPath]?.get)
}

const maxBytes = 32 * 1024 * 1024
const imageMaxBytes = 5 * 1024 * 1024
const mimePattern = /^[a-z0-9][a-z0-9!#$&^_.+-]*\/[a-z0-9][a-z0-9!#$&^_.+-]*$/
const safeName = (name: unknown): name is string =>
  typeof name === "string" &&
  !!name.trim() &&
  Array.from(name).length <= 255 &&
  !/[<>:"/\\|?*\p{Cc}\p{Cf}]/u.test(name) &&
  !/[. ]$/.test(name) &&
  !/^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(name)
const validateInfo = (name: unknown, mime: unknown, size: unknown) => {
  if (
    (name !== null && !safeName(name)) ||
    typeof mime !== "string" ||
    mime.length > 127 ||
    !mimePattern.test(mime) ||
    !Number.isSafeInteger(size) ||
    (size as number) < 0 ||
    (size as number) > maxBytes ||
    (mime.startsWith("image/") &&
      (!(size as number) || (size as number) > imageMaxBytes))
  ) {
    throw new SavedChatFileError("invalidFile", "Invalid saved Chat file name, type or size.")
  }
}
export function readSavedChatFiles(value: unknown): SavedChatFile[] {
  if (value == null) return []
  if (!Array.isArray(value) || value.length > 16)
    throw new Error("Invalid saved Chat file count.")
  let total = 0
  return value.map((file, position) => {
    if (
      !file ||
      file.position !== position ||
      typeof file.sha256 !== "string" ||
      !/^[a-f0-9]{64}$/.test(file.sha256)
    )
      throw new Error("Incomplete saved Chat file descriptor.")
    validateInfo(file.display_name, file.mime_type, file.size_bytes)
    total += file.size_bytes
    if (total > maxBytes) throw new Error("Saved Chat files exceed 32 MiB.")
    return {
      position,
      display_name: file.display_name,
      mime_type: file.mime_type,
      size_bytes: file.size_bytes,
      sha256: file.sha256
    }
  })
}
async function sha256(bytes: ArrayBuffer) {
  return Array.from(
    new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
    (part) => part.toString(16).padStart(2, "0")
  ).join("")
}
export async function verifySavedChatFile(
  file: SavedChatFile,
  bytes: ArrayBuffer
) {
  if (bytes.byteLength !== file.size_bytes)
    throw new SavedChatFileError("fileMismatch", "Saved Chat file size changed.")
  if ((await sha256(bytes)) !== file.sha256)
    throw new SavedChatFileError("fileMismatch", "Saved Chat file digest changed.")
}
export function fullyDescribedImages(row: {
  images?: string[]
  attachments?: SavedChatFile[]
}) {
  const files = row.attachments?.filter((file) =>
    file.mime_type.startsWith("image/")
  )
  return (
    !!files?.length &&
    files.length === row.images?.length &&
    files.every((file, i) => {
      const prefix = "data:" + file.mime_type + ";base64,"
      const image = row.images![i]
      return (
        image.startsWith(prefix) &&
        image.length - prefix.length === 4 * Math.ceil(file.size_bytes / 3)
      )
    })
  )
}
export async function verifySavedChatImages(row: {
  images?: string[]
  attachments?: SavedChatFile[]
}) {
  if (!row.attachments?.length) return
  const files = row.attachments.filter((file) =>
    file.mime_type.startsWith("image/")
  )
  if (!files.length && !row.images?.length) return
  if (!fullyDescribedImages(row))
    throw new Error("Saved Chat image manifest differs from its images.")
  for (const [index, file] of files.entries()) {
    const data = row.images![index]
    const raw = atob(data.slice(data.indexOf(",") + 1))
    const bytes = Uint8Array.from(raw, (character) => character.charCodeAt(0))
    await verifySavedChatFile(file, bytes.buffer)
  }
}
export async function prepareSavedChatFiles(files: File[]) {
  if (
    !files.length ||
    files.length > 16 ||
    files.reduce((sum, f) => sum + f.size, 0) > maxBytes
  )
    throw new SavedChatFileError("fileLimit", "Choose up to 16 files totaling 32 MiB.")
  const inputs: SavedChatFileInput[] = []
  const metadata: SavedChatFile[] = []
  for (const file of files) {
    const mime = file.type.toLowerCase() || "application/octet-stream"
    validateInfo(file.name, mime, file.size)
    const bytes = await file.arrayBuffer()
    const dataUrl = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader()
      reader.onload = () => resolve(String(reader.result))
      reader.onerror = () =>
        reject(new Error("Could not read the original file."))
      reader.readAsDataURL(new Blob([bytes], { type: mime }))
    })
    inputs.push({
      display_name: file.name,
      mime_type: mime,
      data_base64: dataUrl.slice(dataUrl.indexOf(",") + 1)
    })
    metadata.push({
      position: metadata.length,
      display_name: file.name,
      mime_type: mime,
      size_bytes: bytes.byteLength,
      sha256: await sha256(bytes)
    })
  }
  return { inputs, metadata }
}
// The selected-history view can change independently of the loaded message list.
// This cache contains only descriptors read under the active server/account.
export const useSavedChatFileIndex = create<{
  ownerKey: string
  chatId: string
  files: Record<string, SavedChatFile[]>
}>(() => ({
  ownerKey: "",
  chatId: "",
  files: {}
}))

export async function downloadSavedChatFile(
  chatId: string,
  messageId: string,
  scope: ChatScope | undefined,
  ownerKey: string,
  file: SavedChatFile
) {
  const [
    { bgRequest },
    { loadServicePromptSnapshot },
    { serverChatMirrorOwnerKey },
    { requestScopeFields }
  ] = await Promise.all([
    import("@/services/background-proxy"),
    import("@/services/service-prompts"),
    import("@/db/dexie/server-chat-mirror"),
    import("@/services/tldw/domains/service-prompts")
  ])
  const snapshot = await loadServicePromptSnapshot([])
  try {
    if (serverChatMirrorOwnerKey(snapshot) !== ownerKey)
      throw new SavedChatFileError("accountChanged", "The connected Chat account changed.")
    const fields = requestScopeFields(snapshot.requestScope)
    const path =
      `/api/v1/chats/${encodeURIComponent(chatId)}/messages/${encodeURIComponent(messageId)}/attachments/${file.position}?${new URLSearchParams(toChatScopeParams(scope))}` as const
    const bytes = await bgRequest<ArrayBuffer>({
      path,
      method: "GET",
      ...fields,
      abortSignal: snapshot.scopeSignal,
      responseType: "arrayBuffer",
      maxResponseBytes: Math.max(1, file.size_bytes)
    })
    await verifySavedChatFile(file, bytes)
    snapshot.scopeSignal.throwIfAborted()
    return new Blob([bytes], { type: file.mime_type })
  } finally {
    snapshot.release()
  }
}
