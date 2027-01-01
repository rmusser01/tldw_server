import { bgRequest, bgUpload, type BgRequestInit } from './background-proxy'
import { getStructuredApiErrorDetail } from './tldw/api-error'
import type { AllowedPath } from './tldw/openapi-guard'
import { appendPathQuery, toAllowedPath } from './tldw/path-utils'

type ScopedAttachmentRequest = Pick<Required<BgRequestInit>, 'servicePromptConfig' | 'headers' | 'abortSignal'>

export type NotesAttachmentLink = {
  name: string
  url: string
  contentType: string | null
}

type AttachmentRecord = {
  file_name?: unknown
  original_file_name?: unknown
  content_type?: unknown
  note_id?: unknown
}

const attachmentPath = (noteId: string) => `/api/v1/notes/${encodeURIComponent(noteId)}/attachments` as const

const attachmentLink = (noteId: string, record: AttachmentRecord, file?: File): NotesAttachmentLink => {
  const fileName = record?.file_name
  if (typeof fileName !== 'string' || !fileName.trim() || /[/\\]/.test(fileName) ||
      fileName === '.' || fileName === '..' ||
      (record.note_id != null && String(record.note_id) !== noteId)) {
    throw new Error('Incomplete attachment response.')
  }
  const name = typeof record.original_file_name === 'string' && record.original_file_name.trim()
    ? record.original_file_name
    : file?.name || fileName
  // Match the server's encoded download path, including Markdown delimiters.
  const encodedFileName = encodeURIComponent(fileName).replace(/[!'()*]/g, char =>
    `%${char.charCodeAt(0).toString(16).toUpperCase()}`
  )
  return {
    name,
    url: `${attachmentPath(noteId)}/${encodedFileName}`,
    contentType: typeof record.content_type === 'string' ? record.content_type : file?.type || null
  }
}

export async function uploadNoteAttachment(
  noteId: string, file: File, options: ScopedAttachmentRequest
): Promise<NotesAttachmentLink> {
  const record = await bgUpload<AttachmentRecord>({
    ...options,
    path: attachmentPath(noteId),
    method: 'POST',
    directFile: file,
    fileFieldName: 'file'
  })
  return attachmentLink(noteId, record, file)
}

export async function listNoteAttachmentLinks(
  noteId: string, cursor: string | null, options: ScopedAttachmentRequest
) {
  const path = attachmentPath(noteId)
  if (!cursor) {
    try {
      const result = await bgRequest<{ attachments: AttachmentRecord[]; note_id: string }>({
        ...options, path, method: 'GET'
      })
      if (!Array.isArray(result?.attachments) || String(result.note_id) !== noteId) {
        throw new Error('Incomplete attachment list.')
      }
      return { links: result.attachments.map(record => attachmentLink(noteId, record)), nextCursor: null }
    } catch (error) {
      const details = error && typeof error === 'object' && 'details' in error ? error.details : error
      if (getStructuredApiErrorDetail(details)?.error_code !== 'notes_attachment_list_requires_pagination') {
        throw error
      }
    }
  }
  const query = cursor ? `?cursor=${encodeURIComponent(cursor)}` : ''
  const page = await bgRequest<{ items: AttachmentRecord[]; next_cursor: string | null }>({
    ...options, path: `${path}/canonical${query}`, method: 'GET'
  })
  if (!Array.isArray(page?.items)) throw new Error('Incomplete attachment page.')
  return { links: page.items.map(record => attachmentLink(noteId, record)), nextCursor: page.next_cursor }
}

export type CanonicalAttachmentState = "live" | "tombstoned" | "all"

export type CanonicalNoteAttachment = {
  attachment_id: string
  dataset_id?: string
  note_id?: string
  file_name: string
  original_file_name?: string
  content_type?: string | null
  size_bytes?: number | null
  blob_hash?: string | null
  availability?: "available" | "metadata_only" | "missing" | "failed" | "quarantined" | "deleted" | string
  state?: "live" | "tombstoned" | string
  blob_status?: string | null
  blob_available?: boolean
  deleted?: boolean
  version?: number
  etag?: string
  created_at?: string | null
  last_modified?: string | null
}

export type CanonicalNoteAttachmentMutationResult = CanonicalNoteAttachment & {
  idempotent_replay?: boolean
  item?: CanonicalNoteAttachment
}

export type CanonicalNoteAttachmentPage = {
  items: CanonicalNoteAttachment[]
  next_cursor?: string | null
  has_more?: boolean
}

const makeIdempotencyKey = (prefix: string): string => {
  const rand =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
  return `${prefix}-${rand}`
}

const encodeId = (value: string | number): string => encodeURIComponent(String(value))

export const listCanonicalNoteAttachments = async (
  noteId: string | number,
  options: { state?: CanonicalAttachmentState; limit?: number; cursor?: string | null } = {}
): Promise<CanonicalNoteAttachmentPage> => {
  const params = new URLSearchParams()
  if (options.state) params.set("state", options.state)
  if (options.limit != null) params.set("limit", String(options.limit))
  if (options.cursor) params.set("cursor", options.cursor)
  const qs = params.toString()
  return bgRequest<CanonicalNoteAttachmentPage, AllowedPath, "GET">({
    path: appendPathQuery(
      toAllowedPath(`/api/v1/notes/${encodeId(noteId)}/attachments/canonical`),
      qs ? `?${qs}` : ""
    ),
    method: "GET"
  })
}

export const renameCanonicalNoteAttachment = async (
  noteId: string | number,
  attachmentId: string,
  fileName: string,
  etag?: string
): Promise<CanonicalNoteAttachmentMutationResult> =>
  bgRequest<CanonicalNoteAttachmentMutationResult, AllowedPath, "PATCH">({
    path: toAllowedPath(
      `/api/v1/notes/${encodeId(noteId)}/attachments/by-id/${encodeId(attachmentId)}`
    ),
    method: "PATCH",
    headers: {
      "Idempotency-Key": makeIdempotencyKey("rename-attachment"),
      ...(etag ? { "If-Match": etag } : {})
    },
    body: { file_name: fileName }
  })

export const deleteCanonicalNoteAttachment = async (
  noteId: string | number,
  attachmentId: string,
  etag?: string
): Promise<CanonicalNoteAttachmentMutationResult> =>
  bgRequest<CanonicalNoteAttachmentMutationResult, AllowedPath, "DELETE">({
    path: toAllowedPath(
      `/api/v1/notes/${encodeId(noteId)}/attachments/by-id/${encodeId(attachmentId)}`
    ),
    method: "DELETE",
    headers: {
      "Idempotency-Key": makeIdempotencyKey("delete-attachment"),
      ...(etag ? { "If-Match": etag } : {})
    }
  })

export const restoreCanonicalNoteAttachment = async (
  noteId: string | number,
  attachmentId: string,
  etag?: string
): Promise<CanonicalNoteAttachmentMutationResult> =>
  bgRequest<CanonicalNoteAttachmentMutationResult, AllowedPath, "POST">({
    path: toAllowedPath(
      `/api/v1/notes/${encodeId(noteId)}/attachments/by-id/${encodeId(attachmentId)}/restore`
    ),
    method: "POST",
    headers: {
      "Idempotency-Key": makeIdempotencyKey("restore-attachment"),
      ...(etag ? { "If-Match": etag } : {})
    }
  })
